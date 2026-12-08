"""Invertible word-dependent affine coordinate changes on half of each value head."""
import torch


def unpack_frame(weight, heads):
    shear, origin_x, origin_y = weight.unflatten(-1, (heads, -1)).chunk(3, dim=-1)
    return shear.float().tanh().to(weight.dtype), origin_x, origin_y


def to_shared_frame(value, frame):
    shear, origin_x, origin_y = frame
    width = shear.size(-1)
    x, y, fixed = value.split((width, width, 2*width), dim=-1)
    return torch.cat((x + origin_x, y + shear*x + origin_y, fixed), dim=-1)


def from_shared_frame(value, frame):
    shear, origin_x, origin_y = frame
    width = shear.size(-1)
    x, y, fixed = value.split((width, width, 2*width), dim=-1)
    local_x = x - origin_x
    return torch.cat((local_x, y - origin_y - shear*local_x, fixed), dim=-1)
