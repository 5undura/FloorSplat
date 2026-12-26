"""Floor plan as a user would click it: corridor boxes read off the CAD walls (metres), and which boxes each section walked through.
args: floor, project folder. Adds floorplan/plan.json and rooms: to project.yaml. No doors: these corridors run into each other without one."""
import sys,yaml; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from floorsplat.space.model import SpaceModel
B={'BE_2':({'c1':(67.2,18,70.6,56.7),'c2':(70.6,47.7,95.4,50),'c3':(47.4,34.2,67.2,36),'c4':(70.6,34.2,88.2,36),'c5':(85.3,27,87.2,34.2),'c6':(45,18,47.4,48.9),
'c7':(14.4,48.9,67.2,51.3),'c8':(12,18.4,14.4,52.5)},dict(a=['c1','c2'],b=['c1'],c=['c4','c5'],d=['c3','c6'],e=['c6','c7'],f=['c7','c8'])),
'E2_2':({'n1':(2.5,39.7,54.8,41.5),'mid':(54.8,28,58.4,42.7),'n2':(58.4,39.7,122.5,41.4),'hall':(53,21,63,28),'s1':(63,21,117,24),'el':(114.8,24,117,39.7),
's2':(9,27.8,53,30),'wl':(10.7,30,13,39.7)},dict(a=['n1'],b=['mid','hall'],c=['hall','s1'],d=['el','n2'],e=['n2'],f=['mid'],g=['s2'],h=['wl','n1'])),
# held-out floors: read off maps/<floor>/walls.csv and the walked path, before any placement with a plan
'PS_2':({'s':(76.7,3,78.6,28.3),'e':(75.9,28.3,79.4,38.7),'n':(68.7,38.8,71.1,74),'up':(15.4,36.4,75.9,38.8),'wl':(15.4,28.3,23.3,36.4),'low':(23.3,28.3,42.5,29.9),
'in':(23.4,29.9,35.8,36.4),'hall':(35.9,29.9,71,36.4),'hl':(62.2,28.3,75.9,29.9)},dict(a=['s','e'],b=['up','n'],c=['n','up'],d=['up','wl','low'],e=['low','in','hall'],f=['hall','hl'])),
'BE_0':({'ea':(63.6,26.9,95.4,29.4),'v':(62,5,63.6,35.3),'m':(19.5,33,62,35.3),'n':(33.7,35.3,35.5,43.2),'s':(34,26.9,36.2,33),'wl':(8.1,26.9,19.5,35.3)},
dict(a=['ea'],b=['v','m','n'],c=['m','wl'],d=['wl','m','s'],e=['s','m','v'])),
'E2_3':({'n1':(3,21.8,56.5,23.7),'n2':(56.5,21.8,120,23.7),'mid':(55.2,12.3,57.7,21.8),'hall':(52,3.2,60,12.3),'s1':(9.5,10.1,52,12.3),'s2':(60,10.1,120,12.3),
'w':(11,12.3,16.6,21.8),'el':(114.8,12.3,116.8,21.8)},dict(a=['n1'],b=['n2'],c=['el'],d=['s2','hall'],e=['hall','mid'],f=['hall','s1'],g=['w'])),
'BE_1':({'sc':(65.7,22.1,71.8,46.5),'lob':(65.7,46.5,71.8,50.2),'ne':(71.8,46.5,91.3,50.2),'ev':(89.9,33.7,91.3,46.5),'nl':(65.7,50.2,75.4,57),'nc':(11.5,48.9,65.7,51.4),
'nr':(33.1,51.4,36.4,57),'wc':(9.2,19,11.5,51.4),'op':(11.5,30.9,15.7,36.4),'ch':(15.7,25,29.5,39.5),'h':(27.9,39.5,29.5,48.9)},
dict(a=['sc','lob'],b=['ne','ev'],c=['ev','ne','nl'],d=['nl','nc','nr'],e=['nr','nc','wc'],f=['wc'],g=['wc','op','ch'],h=['ch','h']))}
F,p=sys.argv[1],Path(sys.argv[2]); m=SpaceModel({'kind':'boxes'})
for k,(a,b,c,d) in B[F][0].items(): m.add_box_room(((a+c)/2,(b+d)/2),(c-a,d-b),id=k,name=k)
(p/'floorplan').mkdir(exist_ok=True); m.save(p/'floorplan/plan.json')
y=yaml.safe_load(open(p/'project.yaml'))
for s in y['sections']: s['rooms']=B[F][1][s['name']]
yaml.safe_dump(y,open(p/'project.yaml','w'),sort_keys=False)
