"""Build a sparse railway with route shortcuts and population-driven branches."""
import json, sys
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.spatial import cKDTree

def design(city):
    nodes = city['peaks'].copy()
    n = len(nodes)
    D = cdist(nodes,nodes)
    tree = minimum_spanning_tree(D).tocoo()
    edges = [(int(i),int(j)) for i,j in zip(tree.row, tree.col)]
    routes = shortest_path(tree.tocsr(), directed=False)
    scale = D + np.eye(n)
    while routes.sum() and (routes/scale).sum() > 1.28*n*(n-1):
        a,b = np.where(np.triu(routes > D*1.35,1))
        if not len(a): break
        via = routes[a,:,None] + D[a,b,None,None] + routes[b,None,:]
        gain = (np.maximum(routes-via,0)/scale).sum((1,2))
        k = np.argmax(gain / D[a,b])
        edges.append((int(a[k]),int(b[k])))
        routes = np.minimum(routes,np.minimum(via[k],via[k].transpose()))
    # Rank new links by km of exposed bridges they protect per added km.
    import networkx as nx
    graph = nx.Graph(edges)
    while True:
        exposed = sorted(nx.bridges(graph))
        if not exposed: break
        benefit = np.zeros_like(D)
        for i,j in exposed:
            graph.remove_edge(i,j)
            side = np.zeros(n,bool)
            side[list(nx.node_connected_component(graph,i))] = True
            benefit += (side[:,None] != side) * D[i,j]
            graph.add_edge(i,j)
        for i,j in edges: benefit[i,j] = benefit[j,i] = 0
        if benefit.max()==0: break
        i,j = map(int,np.unravel_index((benefit/scale).argmax(),D.shape))
        graph.add_edge(i,j)
        edges.append((i,j))
    cells = np.array(city['people'],float)
    points, weights = cells[:,:2], cells[:,2].copy()
    total = weights.sum()
    lookup = cKDTree(points)
    # Split long segments to allow branches anywhere along the route.
    links = []
    def add(i,j):
        start,end = np.array(nodes[i]),np.array(nodes[j])
        steps = int(np.linalg.norm(end-start)/.45)+1
        samples = np.linspace(start,end,steps*12+1)
        for group in lookup.query_ball_point(samples,.9995):
            weights[group]=0
        for xy in samples[12:-1:12]:
            links.append([i,len(nodes)])
            i=len(nodes)
            nodes.append(xy.tolist())
        links.append([i,j])
    for i,j in edges: add(i,j)
    # Candidate termini between nearby cells.
    candidates = np.vstack([points,points+[.5,.5],points+[-.5,.5],points+[.5,-.5],points+[-.5,-.5]])
    candidates = np.unique(candidates,axis=0)
    candidates = candidates[np.abs(candidates).max(1)<=30.5]
    from scipy.sparse import csr_matrix
    cover = cKDTree(candidates).sparse_distance_matrix(lookup,.999,output_type='coo_matrix')
    cover.data[:] = 1
    cover = csr_matrix(cover)
    dist, src = cKDTree(nodes).query(candidates)
    for step in range(600):
        if weights.sum() < .23*total: break
        gain = cover @ weights

        best = np.argmax(gain/(dist+.3))
        if gain[best]<=0: break
        offset=len(nodes)
        nodes.append(candidates[best].tolist())
        add(int(src[best]),len(nodes)-1)
        nd, ni = cKDTree(nodes[offset:]).query(candidates, distance_upper_bound=4)
        improve = nd < dist
        dist[improve], src[improve] = nd[improve], ni[improve]+offset
    return dict(nodes=nodes,links=links,peaks=list(range(n)))

if __name__ == '__main__':
    with open(sys.argv[1]) as f: net=design(json.load(f))
    with open(sys.argv[2],'w') as f: json.dump(net,f)
