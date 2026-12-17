import numpy as np
import pytest


def test_geometry_is_independent_and_conflict_is_preserved():
    from scratch.m3.qa.surface_contract import flags, direct, OCCLUDED, THROUGH, FAR, MULTI, NO_DEPTH
    q = dict(valid=np.array([0,4,3,6,4]),same=np.array([0,0,3,3,4]),
             occluded=np.array([0,4,0,0,0]),farther_visible=np.array([0,0,0,3,0]))
    g = flags(q, np.array([False,True,False,False,True]), 3)
    assert g.tolist()==[NO_DEPTH,OCCLUDED|FAR,MULTI,MULTI|THROUGH,MULTI|FAR]
    assert direct(g).tolist()==[False,False,True,False,False]
    with pytest.raises(ValueError):
        flags(q,np.ones(1,dtype=bool),3)


def test_facade_uses_normal_not_position_and_only_shared_edges_touch():
    from scratch.m3.qa.surface_contract import sectors, keys, contact
    # Two opposite faces near the same corner; reversed winding is allowed.
    normals = np.array([[1.,0,0],[0,-1,0],[1,0,0],[0,1,0]])
    pos = np.array([[1,4],[1,4],[-5,-2],[-5,-2]])
    assert sectors(normals,pos).tolist() == [0,1,2,3]
    ground = np.sort(keys(np.array([[0,1,2]]),6).ravel())
    faces = np.array([[1,0,3],[1,4,5],[2,1,3]])
    assert contact(ground,faces,6).tolist()==[True,False,True]


def test_clearance_requires_clear_segment_in_full_scene_at_both_heights():
    # Isolate Open3D so a later lazy-import assertion remains meaningful.
    from multiprocessing import get_context
    job = get_context('spawn').Process(target=_test_clearance_requires_clear_segment_in_full_scene_at_both_heights)
    job.start()
    job.join()
    assert job.exitcode == 0


def _test_clearance_requires_clear_segment_in_full_scene_at_both_heights():
    from scratch.m3.qa.surface_contract import clear
    from scratch.m3.qa.face_depth import ply_scene
    # A single thin barrier across the second probe at its lower height.
    v = np.array([[0,-1,0],[0,1,0],[0,0,1.8]])
    ray = ply_scene(v, np.array([[0,1,2]]))
    a = np.array([[-1,2,0],[-1,0,0]], float)
    b = a + [2,0,0]
    assert clear(ray,a,b,[1.5,2]).tolist()==[True,False]
    assert clear(ray,a,b,[2]).all()
    with pytest.raises(ValueError):
        clear(ray,a,a,[1.5])


def test_no_ground_is_not_contact_and_low_roof_is_not_a_wall():
    from scratch.m3.qa.surface_contract import sections, MULTI
    v = np.array([[0,0,5],[1,0,5],[0,1,5],[0,0,1]],float)
    f = np.array([[0,1,2],[0,1,3]])
    g = dict(x0=-1,y0=-1,step=.5,nx=4,ny=4)
    state = np.array([MULTI,0])
    cat = dict(surface_center=[.5,.5,3],z_p02_p50_p98_m=[1,3,5],faces=2)
    summary, group = sections(v,f,np.array([0,1]),cat,.5,g,np.full((4,4),np.nan),
                              np.array([],int),state,np.array([2,1]),np.array([1,0]))
    assert summary['roof']['geometry_m2']==.5
    assert summary['roof']['semantic_m2']==0
    assert summary['foot']['faces']==0 and summary['terrain_missing_faces']==2
    assert summary['minus_y']['faces']==1
    assert group.tolist()==[1,5]


def test_ground_does_not_use_canopies_or_unsupported_faces():
    from scratch.m3.qa.surface_contract import ground_mask, MULTI, FAR
    t = dict(face=np.array([[0,1,2,-1,3]]),observed_ground=np.array([[1,1,1,0,0]],bool))
    lab = np.array([2,2,3,4]); ev = np.array([1,1,1,1])
    state = np.array([MULTI,MULTI|FAR,MULTI,MULTI])
    assert ground_mask(t,lab,ev,state).tolist()==[[True,False,False,False,False]]


def test_one_passage_record_protects_only_its_transect():
    # Isolate Open3D so a later lazy-import assertion remains meaningful.
    from multiprocessing import get_context
    job = get_context('spawn').Process(target=_test_one_passage_record_protects_only_its_transect)
    job.start()
    job.join()
    assert job.exitcode == 0


def _test_one_passage_record_protects_only_its_transect():
    from scratch.m3.qa.surface_contract import corridors
    from scratch.m3.qa.face_depth import ply_scene
    ray = ply_scene(np.eye(3)+100,np.array([[0,1,2]]))
    g = dict(nx=6,ny=3,x0=0,y0=0,step=.5)
    cover = np.zeros((3,6),bool); mask=cover.copy();mask[1,1:4]=True
    ground = np.zeros_like(cover,dtype=float); lines=[]
    result=corridors(ray,g,ground,cover,mask,3,lines)
    assert result == dict(tested=1,clear=1,missing_terrain=0)
    assert cover.sum()==5 and lines[0][0]==3
    ground[1,0]=np.nan
    assert corridors(ray,g,ground,cover,mask,3,lines)['missing_terrain']==1
