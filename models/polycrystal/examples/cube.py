"""Write a small one-element, traction-controlled comparison case with 3 orientations."""
from point import load_grains, properties, write_card, call
import numpy as np
from pathlib import Path

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
folder = parser.parse_args().out
folder.mkdir(parents=True, exist_ok=True)
p = properties(load_grains(Path(__file__).with_name("weighted.csv")))
write_card(folder/"weighted.inp", p)
deck = """*Heading
3-orientation HCP Ti, 298 K, 100 MPa tension on face 2 (z=1)
*Node, nset=ALLN
1, 0, 0, 0
2, 1, 0, 0
3, 1, 1, 0
4, 0, 1, 0
5, 0, 0, 1
6, 1, 0, 1
7, 1, 1, 1
8, 0, 1, 1
*Element, type=C3D8, elset=CUBE
1, 1, 2, 3, 4, 5, 6, 7, 8
*Solid Section, elset=CUBE, material=HCP
,
""" + (folder/"weighted.inp").read_text() + """*Initial Conditions, type=TEMPERATURE
ALLN, 298.
** Remove rigid modes while allowing uniform shear strains
*Boundary
1, 1, 3
2, 2, 3
4, 3, 3
*Step, nlgeom=NO
*Static
1., 1.
** Uniform tensile tractions on top and bottom, unit area
*Cload
1, 3, -25.
2, 3, -25.
3, 3, -25.
4, 3, -25.
5, 3, 25.
6, 3, 25.
7, 3, 25.
8, 3, 25.
*Output, field
*Element Output
S, E, SDV
*Node Output
U
*End Step
"""
(folder/"cube.inp").write_text(deck)
strain = np.linalg.solve(call(p,np.zeros(6),298)[1], [0,0,100,0,0,0])
s,_,_,_,mean,second = call(p,strain,298)
with open(folder/"cube_reference.txt","w") as f:
    print("Material-point prediction, not an FE run. Components 11 22 33 12 13 23.",file=f)
    print("Stress (MPa):",s,file=f)
    print("Engineering strain:",strain,file=f)
    print("Per-orientation mean stresses (MPa):\n",mean,file=f)
    print("Raw 33,33 entries (MPa^2):",second[:,2,2],file=f)
