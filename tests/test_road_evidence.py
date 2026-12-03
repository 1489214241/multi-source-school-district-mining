"""Road identities, exemplar isolation, and exact no-road residual controls."""
import numpy as np
from multisource_zoning.road_evidence import RoadIndex, exemplar_prior, adjust_logits, build_metrics


def test_road_fragments_count_once_but_distinct_roads_accumulate():
    ways = [{"cls":"major","name":name,"wid":i,"xy":[[x,-2],[x,2]]}
            for i,(name,x) in enumerate([("A",1),("A",1.1),("B",3)])]
    ways.append({"cls":"river","name":"C","xy":[[2,-2],[2,2]]})
    idx = RoadIndex(ways,{"A"})
    counts = idx.counts(np.array([[0.,0.],[0.,3.]]),np.array([[4.,0.],[4.,3.]]))
    np.testing.assert_array_equal(counts,[[2,0,0,0,1],[0,0,0,0,0]])
    np.testing.assert_array_equal(idx.penalty(np.array([[0.,0.]]),np.array([[4.,0.]])),[1800])


def test_excluded_self_reference_and_unreachable_graph_do_not_vote():
    metric = {"x":np.array([[np.inf,100.,800.],[np.inf,np.inf,np.inf]]),
              "labels":np.array([[1,0],[0,1],[1,0]]),"campus_mask":np.array([False,False,True])}
    p,c = exemplar_prior(metric,"x",300.,0.)
    np.testing.assert_array_equal(p,[[0,1],[0,0]])
    assert c[0] > 0 and c[1] == 0
    lg = np.array([[2.,-1.],[3.,4.]],dtype=np.float32)
    out = adjust_logits(lg,p,c,.5)
    np.testing.assert_allclose(out[1],lg[1],atol=1e-5)


def test_equal_road_and_no_road_prior_is_exact_identity():
    lg = np.array([[2.,-1.]],dtype=np.float32)
    p = np.array([[.3,.7]],dtype=np.float32)
    np.testing.assert_array_equal(adjust_logits(lg,p,np.ones(1),2.,plain_prior=p),lg)


def test_graph_and_direct_metrics_keep_self_group_exclusion_and_road_monotonicity(monkeypatch):
    import multisource_zoning.road_evidence as module
    monkeypatch.setattr(module,"recover_exact_campus_xy_from_pack",lambda p:np.array([[0.,0.],[4.,0.]]))
    pack={"coords":np.array([[0.,0.],[2.,0.],[4.,0.]]),"groups":np.array(["a","b","c"]),
          "unit_xy":np.array([[0.,0.],[4.,0.]]),"unit_grp":np.array(["a","c"]),
          "unit_mat":np.eye(2),"valid_camp":np.ones(2,bool),"school_ids":["s1","s2"],"site_ids":["a","b","c"]}
    ways=[{"cls":"secondary","name":"boundary","xy":[[1.,-2.],[1.,2.]]}]
    metrics,audit=build_metrics(pack,ways,k=2)
    for mode in ("direct","graph"):
        assert np.isinf(metrics[mode+"_road"][0,0])
        assert np.isinf(metrics[mode+"_plain"][2,1])
        assert np.all(metrics[mode+"_road"] >= metrics[mode+"_plain"])
    assert metrics["graph_road"][1,0] > metrics["graph_plain"][1,0]
    assert audit["self_group_reference_pairs_excluded"] == 2
    from multisource_zoning.road_feature_tree import road_features
    road=road_features(metrics,True)
    plain=road_features(metrics,False)
    assert road.shape==(3,2,32)
    np.testing.assert_array_equal(road[:,:,:8],plain[:,:,:8])
    np.testing.assert_array_equal(road[:,:,16:24],plain[:,:,16:24])
    assert np.any(road[:,:,8:16] != plain[:,:,8:16])
    dropped=road_features(metrics,True,np.ones((3,2),bool))
    assert not dropped[:,:,3].any()
    np.testing.assert_array_equal(dropped[:,:,4:8],road[:,:,4:8])
