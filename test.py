# import torch
# import time

# #8 GPU

# a = torch.rand(1000000, 10).to("cuda:0")
# b = torch.rand(1000000, 10).to("cuda:1")
# c = torch.rand(1000000, 10).to("cuda:2")
# d = torch.rand(1000000, 10).to("cuda:3")
# e = torch.rand(1000000, 10).to("cuda:4")
# f = torch.rand(1000000, 10).to("cuda:5")
# g = torch.rand(1000000, 10).to("cuda:6")
# h = torch.rand(1000000, 10).to("cuda:7")

# while True:
#     a = a * a
#     b = b * b
#     c = c * c
#     d = d * d
#     e = e * e
#     f = f * f
#     g = g * g
#     h = h * h
#     time.sleep(0.01)
#     print('Allocated:', round(torch.cuda.memory_allocated(0) / 1024 ** 3, 1), 'GB')


import torch
import torch.nn.functional as F

import models_pretrain

# segment = 8 
# tokens_per_segment = 16

# mask_t = torch.tril(torch.ones((int(segment//2), int(segment//2)), dtype=torch.float))
# mask_i = torch.ones((int(segment//2), int(segment//2)), dtype=torch.float)
# mask = torch.cat([mask_t, mask_i], dim=0)
# mask = F.pad(mask, (0, 4))
# mask = mask.masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, 0)
# mask = torch.repeat_interleave(mask, repeats=tokens_per_segment, dim=0)
# mask = torch.repeat_interleave(mask, repeats=tokens_per_segment, dim=1)


model = models_pretrain.__dict__["arm_base_pz16"](norm_pix_loss=True).cuda()

inputs = torch.randn(8, 3, 192, 192)
inputs = inputs.cuda()

outs = model(inputs).mean()

print(outs)
