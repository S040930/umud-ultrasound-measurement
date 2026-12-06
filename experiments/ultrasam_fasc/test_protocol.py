"""Offline protocol tests. Not executed as part of the implementation delivery."""
import _bootstrap  # noqa: F401
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from data import target, Images
from run import lr_at, loss


def test_thin_line_and_nearest():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'line.png'; y=np.zeros((1024,1536),np.uint8);y[501,:]=255
        Image.fromarray(y).save(p)
        out=target(p)
        assert out.shape==(512,768) and out.sum()>0
        Image.fromarray(np.array([[0,255],[255,0]],np.uint8)).save(p)
        assert set(np.unique(target(p)))=={0.,1.}


def test_schedule_optimizer_steps():
    s=10;t=400
    assert lr_at(29,t,s,True)==0
    assert lr_at(39,t,s,True)==1
    assert abs(lr_at(t-1,t,s,True)-.1)<1e-9
    assert abs(lr_at(t-1,t,s,False)-.1)<1e-9


def test_loss_and_accumulation():
    torch.manual_seed(42)
    a=torch.randn(5,1,8,8,requires_grad=True);y=(torch.rand_like(a)>.8).float()
    expected=torch.autograd.grad(loss(a,y),a)[0]
    b=a.detach().clone().requires_grad_()
    for sl in (slice(0,2),slice(2,4),slice(4,5)):
        (loss(b[sl],y[sl])*len(b[sl])/5).backward()
    torch.testing.assert_close(expected,b.grad)


def test_shared_data_and_flip():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);x=np.tile(np.arange(768,dtype=np.uint16)%256,(512,1)).astype(np.uint8)
        Image.fromarray(x).save(root/'x.png');Image.fromarray((x>240).astype(np.uint8)*255).save(root/'y.png')
        rr=[dict(image_path='x.png',mask_path='y.png')]
        ds=Images(root,rr,True)
        torch.manual_seed(42);a=ds[0]
        torch.manual_seed(42);b=ds[0]
        torch.testing.assert_close(a[0],b[0]);torch.testing.assert_close(a[1],b[1])
