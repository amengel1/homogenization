"""Separate sampling, c-axis integration and shape quadrature (CSV to stdout)."""
import csv
import sys
from check_hcp_step1 import tension, uniform_axes, random_grains, SPHERE, OBLATE

writer = csv.writer(sys.stdout)
writer.writerow(["rule", "N", "seed", "orientation_order", "shape_order", "shape",
                 "K", "E3_GPa", "between_MPa", "within_MPa", "total_MPa"])


def compare(grains, seed="", order="", angular=12):
    for T in (298,773):
        for shape,axes in (("sphere",SPHERE), ("oblate",OBLATE)):
            stats,_ = tension(grains,T,axes,angular)
            writer.writerow(["uniform" if order else "random", len(grains), seed, order,
                             angular, shape, T, *stats])


for n in (50,500,2000):
    for seed in range(10):
        compare(random_grains(n,seed),seed=seed)
for order in (8,16,24):
    compare(uniform_axes(order),order=order)
fixed = uniform_axes(24)
for angular in (6,8,16,20):
    compare(fixed,order=24,angular=angular)
