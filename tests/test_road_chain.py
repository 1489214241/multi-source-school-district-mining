import numpy as np
from shapely.geometry import Point
from multisource_zoning.road_chain import compile_chain


def test_ordered_chain_preserves_concave_staircase_instead_of_halfplane_intersection():
    pts=[(0,0),(3000,0),(3000,1000),(1000,1000),(1000,3000),(0,3000),(0,0)]
    names=['南路','东路','折横路','折竖路','北路','西路']
    dirs=['北','西','南','西','南','东']
    ways=[{'name':name,'cls':'secondary','xy':np.array([pts[i],pts[i+1]],float)} for i,name in enumerate(names)]
    text='→'.join(n+'以'+d for n,d in zip(names,dirs))
    poly,audit=compile_chain(text,ways,np.array([500.,500.]))
    assert poly.is_valid and poly.area==5000000
    assert poly.covers(Point(500,2000))
    assert not poly.covers(Point(2000,2000))
    assert audit['direction_consistency']==1.
