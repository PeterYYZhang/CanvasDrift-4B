"""FLUX.2 Klein 4B native concatenated reference tokens in the 1244 pipeline."""
from functools import partial
from pathlib import Path
from contextlib import nullcontext

import torch
from einops import rearrange
from PIL import Image

from flux2.sampling import batched_prc_img, batched_prc_txt, default_images_prep, default_prep
from canvasdriftv4.rgb_refine import encode_rgb
from canvasdriftv4_clear.decode_rows import row_convolutions
from canvasdriftv4_clear.rope import scaled_rope, chunked_rope, proposal_ntk, rope_options

from .native_concat_attention import NativeConcatAttention
from canvasdrift.pipeline import NativeClock1244Pipeline


class ImageCondition:
    def __init__(self,pipe):
        self.pipe=pipe;self.cfg=pipe.cfg.image_reference
        self.attention=NativeConcatAttention(pipe.cfg.clear)
        self.latents=[];self.gpu_latents={};self.aligned=False;self.sources=[]
        self.encode_calls=0

    @torch.no_grad()
    def prepare(self,path):
        self.latents.clear();self.gpu_latents.clear();self.encode_calls=0
        paths=[path] if isinstance(path,(str,Path)) else list(path)
        if not paths:raise ValueError('At least one reference image is required')
        paths=[Path(item).resolve() for item in paths]
        images=[]
        for item in paths:
            if not item.is_file():raise FileNotFoundError(item)
            with Image.open(item) as source:images.append(source.convert('RGB'))
        requested=self.cfg.mode
        self.aligned=(all(image.size==(self.pipe.cfg.output_size,)*2 for image in images)
                      if requested=='auto' else requested=='aligned_local')
        if self.aligned and any(image.size!=(self.pipe.cfg.output_size,)*2 for image in images):
            raise ValueError('aligned_local references must all match the output resolution')
        self.sources=[str(item) for item in paths]
        if self.aligned:
            pg=self.pipe.cfg.progressive
            sizes=[self.pipe.cfg.base_cfg.base_res]+(pg.stage_sizes or
                   [pg.mid_size]*pg.mid_steps+[self.pipe.cfg.output_size]*self.pipe.cfg.hr_steps)
            sizes=sorted(set(sizes))
        else:sizes=[]
        den=self.pipe.den
        context=partial(row_convolutions,self.pipe.cfg.clear.decode_chunk_rows,
            threshold_elements=self.pipe.cfg.proposal_input.rgb_conv_threshold_elements)
        encoded_sizes=[]
        try:
            if den.device.type=='cuda':
                den.model.to('cpu');den.text_encoder.to('cpu')
                torch.cuda.empty_cache()
            for image in images:
                bank={};record=[]
                for side in sizes if self.aligned else [None]:
                    if side is None:
                        # FLUX's native limit is 1024² pixels per image when
                        # more than one reference is supplied.
                        rgb=default_prep(image,limit_pixels=(1024**2 if len(images)>1 else 2024**2))
                    else:
                        resized=image if image.width==side else image.resize((side,side),Image.Resampling.LANCZOS)
                        rgb=default_images_prep(resized)
                    h,w=rgb.shape[-2:]
                    if max(h,w)<=2048:
                        latent=den.ae.encode(rgb[None].to(device=den.device,dtype=torch.float32))[0].float()
                    else:
                        # The native CLI caps reference pixels; the aligned 4K
                        # extension uses the existing memory-bounded encoder.
                        latent=encode_rgb(self.pipe,rgb,convolution_context=context)
                    expected=(den.channels,h//16,w//16)
                    if latent.shape!=expected:raise RuntimeError(f'Encoded reference shape {latent.shape} != {expected}')
                    bank[expected[-2:]]=latent.detach().to(device='cpu',dtype=den.dtype)
                    record.append([h,w]);self.encode_calls+=1
                    del rgb,latent
                self.latents.append(bank);encoded_sizes.append(record)
        finally:
            den.model.to(device=den.device,dtype=den.dtype)
            den.text_encoder.to(den.device)
            if den.device.type=='cuda':torch.cuda.empty_cache()
        self.pipe.log.setdefault('image_reference',{}).update(dict(
            paths=self.sources,input_pixels=[list(image.size) for image in images],
            mode='aligned_local' if self.aligned else 'global',
            encoded_sizes=encoded_sizes,encode_calls=self.encode_calls,
            time_ids=[self.cfg.time_id*(i+1) for i in range(len(images))],
            token_interaction='flux_4b_native_concat_bidirectional',
            reference_timestep='same_as_generated',
            reference_preprocessing='native_fp32_at_or_below_2048_memory_bounded_4k'))

    def clear(self):
        self.latents.clear();self.gpu_latents.clear()
        if self.pipe.device.type=='cuda':torch.cuda.empty_cache()

    def _latents(self,height,width):
        result=[]
        for index,bank in enumerate(self.latents):
            key=(height,width) if self.aligned else next(iter(bank))
            if key not in bank:raise ValueError(f'No reference encoding for stage {height}x{width}')
            gpu_key=(index,key)
            if gpu_key not in self.gpu_latents:
                self.gpu_latents[gpu_key]=bank[key].to(self.pipe.device)
            result.append(self.gpu_latents[gpu_key])
        return result

    @torch.no_grad()
    def predict(self,latents,t,prompt_emb,*,radii=None):
        den=self.pipe.den
        if latents.ndim!=4 or latents.shape[1]!=den.channels or not 0<t<=1:
            raise ValueError('Reference prediction needs [B,C,H,W] and positive flow time')
        batch,channels,height,width=latents.shape
        image_local=max(height,width)>self.pipe.cfg.base_cfg.R
        radii=list(radii or [self.pipe._proposal_radius(max(height,width))])
        if len(radii)!=batch:raise ValueError('One radius per prediction is required')
        x=latents.to(device=den.device,dtype=den.dtype)
        if not torch.isfinite(x).all():
            raise RuntimeError(f'Non-finite reference input at t={t}, grid={height}x{width}')
        tokens,ids=batched_prc_img(x)
        order=None;inverse=None
        if image_local:
            order,inverse=self.pipe.clear_attention.permutation(height,width,den.device)
            if order is not None:
                tokens=tokens.index_select(1,order);ids=ids.index_select(1,order)
        refs=[];ref_ids_parts=[];ref_grids=[]
        for index,ref_latent in enumerate(self._latents(height,width)):
            ref_h,ref_w=ref_latent.shape[-2:]
            ref_grids.append([ref_h,ref_w])
            ref_batch=ref_latent[None].expand(batch,-1,-1,-1)
            # Native FLUX assigns separate time coordinates 10, 20, ... to
            # reference images; their spatial coordinates restart at zero.
            times_id=torch.full((batch,1),self.cfg.time_id*(index+1),dtype=torch.int64)
            part,part_ids=batched_prc_img(ref_batch,t_coord=times_id)
            refs.append(part);ref_ids_parts.append(part_ids)
        ref=torch.cat(refs,dim=1);ref_ids=torch.cat(ref_ids_parts,dim=1)
        reference_local=self.aligned and image_local
        if reference_local and order is not None:
            tokens_per_ref=height*width
            ref_order=torch.cat([order+index*tokens_per_ref
                                 for index in range(len(ref_grids))])
            ref=ref.index_select(1,ref_order);ref_ids=ref_ids.index_select(1,ref_order)
        context=prompt_emb.expand(batch,-1,-1).to(den.device,den.dtype)
        context,context_ids=batched_prc_txt(context)
        times=torch.full((batch,),t,device=den.device,dtype=den.dtype)
        guide=torch.ones_like(times)
        clear_before=self.attention.calls
        # Global multi-reference tokens have separate position ID grids. The
        # attention mask only needs their combined token count in this mode.
        mask_ref_h,mask_ref_w=((len(ref_grids)*height,width) if reference_local
                               else (1,ref.shape[1]))
        attention_scope=(self.attention.scope(height=height,width=width,
            text_tokens=context.shape[1],ref_height=mask_ref_h,ref_width=mask_ref_w,
            radii=radii,order=order,reference_local=reference_local)
            if image_local else nullcontext())
        with scaled_rope(den.model,proposal_ntk(self.pipe.cfg.clear,height,width),
                         **rope_options(self.pipe.cfg.clear,height,width,self.pipe.cfg.base_cfg.R)),\
             chunked_rope(self.pipe.cfg.clear.rope_chunk_tokens),attention_scope:
            output=den.model(x=torch.cat((tokens,ref),dim=1),
                x_ids=torch.cat((ids,ref_ids),dim=1),timesteps=times,
                ctx=context,ctx_ids=context_ids,guidance=guide)
        output=output[:,:height*width]
        if inverse is not None:output=output.index_select(1,inverse)
        velocity=output.transpose(1,2).reshape(batch,channels,height,width).float()
        if not torch.isfinite(velocity).all():raise RuntimeError('Non-finite reference-conditioned velocity')
        den.velocity_forward_calls+=1;den.velocity_view_predictions+=batch
        self.pipe.clear_attention.calls+=self.attention.calls-clear_before
        self.pipe.log.setdefault('reference_predictions',[]).append(dict(
            generated_grid=[height,width],reference_grids=ref_grids,
            reference_attention='aligned_local' if reference_local else 'global',
            generated_attention='local' if image_local else 'full',
            reference_tokens=ref.shape[1],model_t=float(t),radii=radii,
            attention_calls=self.attention.calls-clear_before))
        return velocity.detach()


class ReferenceImagePipeline(NativeClock1244Pipeline):
    def __init__(self,cfg,device='cuda',**kwargs):
        if cfg.clear.initial_size is not None or cfg.multiscale_prediction.direct_start:
            raise ValueError('Reference-image trial requires the selected LR1 progressive entrance')
        super().__init__(cfg,device,**kwargs)
        self.image_condition=ImageCondition(self)

    def _handoff_and_reference(self,den,cfg,prompt,seed,**kwargs):
        kwargs['velocity_predictor']=lambda z,t,emb:self.image_condition.predict(z,t,emb,radii=[1]*len(z))
        return super()._handoff_and_reference(den,cfg,prompt,seed,**kwargs)

    def _full_velocity(self,state,t,prompt):
        velocity=self.image_condition.predict(state[None],t,prompt,radii=[1])
        return velocity,0

    def run(self,prompt,seed=None,reference_image=None):
        path=reference_image or self.cfg.image_reference.path
        if path is None:raise ValueError('Pass an image_reference.path or reference_image=...')
        # CanvasDriftV4.run replaces self.log; retain preparation metadata.
        self.log={}
        self.image_condition.prepare(path)
        metadata=self.log['image_reference']
        try:
            result=super().run(prompt,seed)
            self.log['image_reference']=metadata
            return result
        finally:self.image_condition.clear()
