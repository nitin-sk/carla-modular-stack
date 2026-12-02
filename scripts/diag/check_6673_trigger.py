"""Exact replica of OppositeVehicleRunningRedLight's collision-location computation for route 6673 (offline map)."""
import os, sys, math, numpy as np, carla
sys.path.insert(0, os.path.join(os.environ.get('B2D_ROOT', os.path.expanduser('~/av/Bench2Drive')), 'scenario_runner'))
from srunner.tools.scenario_helper import get_junction_topology, filter_junction_wp_direction
xodr = open(sys.argv[1]).read()
m = carla.Map('Town12', xodr)
trig = carla.Location(x=3064.1, y=5650.8, z=369.1)
ego_wp = m.get_waypoint(trig)
starting_wp = ego_wp; d = 0
while not starting_wp.is_junction:
    starting_wp = starting_wp.next(1.0)[0]; d += 1
junction = starting_wp.get_junction()
entry_wps, _ = get_junction_topology(junction)
src = filter_junction_wp_direction(starting_wp, entry_wps, 'opposite')
print('ego trigger→junction', d, 'm; starting_wp', starting_wp.transform.location, 'yaw', round(starting_wp.transform.rotation.yaw, 1))
print('opposite entry wp', src[0].transform.location, 'yaw', round(src[0].transform.rotation.yaw, 1))
def line_pts(loc):  # same as get_geometric_linear_intersection(move_to_junction=True)
    w1 = m.get_waypoint(loc); w2 = w1.next(1)[0]
    while True:
        n = w2.next(1)[0]
        if n.is_junction: break
        w1, w2 = w2, n
    return w1.transform.location, w2.transform.location
e1, e2 = line_pts(starting_wp.transform.location); o1, o2 = line_pts(src[0].transform.location)
h = np.hstack((np.array([(e1.x, e1.y), (e2.x, e2.y), (o1.x, o1.y), (o2.x, o2.y)]), np.ones((4, 1))))
x, y, z = np.cross(np.cross(h[0], h[1]), np.cross(h[2], h[3]))
print('ego line', (round(e1.x,2), round(e1.y,2)), '->', (round(e2.x,2), round(e2.y,2)))
print('adv line', (round(o1.x,2), round(o1.y,2)), '->', (round(o2.x,2), round(o2.y,2)))
if z == 0:
    print('z == 0: parallel lines, no intersection')
else:
    X = (x / z, y / z); print('collision_location', (round(X[0], 1), round(X[1], 1)), 'distance from junction entry %.0f m' % math.dist(X, (starting_wp.transform.location.x, starting_wp.transform.location.y)))
