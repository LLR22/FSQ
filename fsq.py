"""
References codes: https://github.com/duchenzhuang/FSQ-pytorch
References codes: https://github.com/bojone/FSQ
"""


import torch
import torch.nn as nn
import numpy as np
from .encoder import Encoder
from .decoder import Decoder
import pyiqa
from torch import Tensor, int32
from einops import rearrange, pack, unpack



class FSQ(nn.Module):
    def __init__(self, 
                 h_dim=128, res_h_dim=32, n_res_layers=2,
                 n_embeddings=512, embedding_dim=128, beta=0.25, save_img_embedding_map=False):
        super(FSQ, self).__init__()

        
        levels = [6, 6, 6, 6]
        self._levels = torch.tensor(levels, dtype=int32).to('cuda')
        self._basis = torch.cumprod(torch.tensor([1] + levels[:-1]), dim=0, dtype=int32).to('cuda')
        self.num_codes = 6
        self.dim_codes = 4
       
        # encode image into continuous latent space
        self.encoder = Encoder(3, h_dim, n_res_layers, res_h_dim)
        self.pre_fsq_conv = nn.Conv2d(h_dim, self.dim_codes, kernel_size=1, stride=1)
        self.pre_fsq_sigmoid = nn.Sigmoid()


        # decode the discrete latent representation
        self.decoder = Decoder(embedding_dim, h_dim, n_res_layers, res_h_dim)
        self.post_fsq_conv = nn.Conv2d(self.dim_codes, h_dim, kernel_size=1, stride=1)

        if save_img_embedding_map:
            self.img_to_embedding_map = {i: [] for i in range(n_embeddings)}
        else:
            self.img_to_embedding_map = None

    


    def forward(self, x, verbose=False, return_outputs=False):

        z_e = self.encoder(x)

        z_e = self.pre_fsq_sigmoid(self.pre_fsq_conv(z_e))
        z_q_0 = self.quantize(z_e)

        z_q = z_e + (z_q_0 - z_e).detach()

        z_q = self.post_fsq_conv(z_q)
        x_hat = self.decoder(z_q)
       

        if verbose:
            print('original data shape:', x.shape)
            print('encoded data shape:', z_e.shape)
            print('recon data shape:', x_hat.shape)
            assert False

    
        losses_rec_emb = self.loss(x_hat, x) 

        losses = {}
        losses.update(losses_rec_emb)
        if return_outputs:
            return (x_hat), losses
        else:
            return losses

       
    
    def loss(self, x_hat, x):
        mask_ = x > 0
        recon_loss = ((x - x_hat)**2 * mask_.float()).sum(dim=tuple(range(1, x.dim()))) \
             / (mask_.sum(dim=tuple(range(1, x.dim()))) + 1e-6)
        recon_loss = recon_loss.mean() # l2 loss
     
        # recon_loss2 = self.percep_loss_func[0](x_hat * mask_, x * mask_)
          
        losses = {
            'loss_rec': recon_loss,
            # 'loss_rec2': recon_loss2 * 0.1,
        }
        return losses
    

    def quantize(self, x):
        n = self.num_codes - 1
        return torch.round(x * n) / n
    

    def _scale_and_shift(self, zhat: Tensor) :
        
        half_width = self._levels // 2
        half_width = half_width.to(zhat.device)

        return zhat * (self._levels - 1) 
       
    
    def _scale_and_shift_inverse(self, zhat: Tensor) :
        
        half_width = self._levels // 2
        
        return zhat / (self._levels - 1)
        
    def codes_to_indices(self, zhat: Tensor) :
        """Converts a `code` to an index in the codebook."""

        assert zhat.shape[-1] == self.dim_codes
        zhat = self._scale_and_shift(zhat)
        return (zhat * self._basis).sum(dim=-1).to(int32)
    
    def indices_to_codes(
        self,
        indices: Tensor,
        project_out = False
    ) :
        """Inverse of `codes_to_indices`."""

        keep_num_codebooks_dim = 0

        is_img_or_video = indices.ndim >= (3 + int(keep_num_codebooks_dim))

        indices = rearrange(indices, '... -> ... 1')
        codes_non_centered = (indices // self._basis) % self._levels
        codes = self._scale_and_shift_inverse(codes_non_centered)

        if keep_num_codebooks_dim:
            codes = rearrange(codes, '... c d -> ... (c d)')

        if project_out:
            pass

        if is_img_or_video:
            codes = rearrange(codes, 'b ... d -> b d ...')
        codes = codes.to(torch.float16) # 保持精度和原本的codes相同
        return codes

        
