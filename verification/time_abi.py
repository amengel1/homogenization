"""Inclusive Python latency and time inside the ctypes invocation."""
import ctypes
import csv
import statistics
import sys
import time
import numpy as np
import point

# Time exactly the production symbol invocation, after arguments have been
# constructed. The residual includes library lookup and decoding packed STATEV.
native_load = ctypes.CDLL
native_ns = []


class Timed:
    def __init__(self, image):
        self.fn = native_load(image).umat_
        self.umat_ = self

    def __call__(self,*args):
        self.fn.argtypes = self.argtypes
        self.fn.restype = self.restype
        start = time.perf_counter_ns()
        self.fn(*args)
        native_ns.append(time.perf_counter_ns()-start)


output = csv.writer(sys.stdout)
output.writerow(["N","z","mode","alternating","inclusive_us","ctypes_us","driver_us"])
e = np.array([.001,-.0002,-.0004,.0008,.0012,-.0006])
for n in (3,50,500,2000):
    for z in (1.,.2):
        for mode in ((0,1,2) if hasattr(point,"uniform_axes") else (0,1)):
            p = point.properties(point.random_grains(n),axes=(1,1,z))
            p[2] = mode
            for alternating in (0,1):
                native_ns.clear()
                totals = []
                try:
                    ctypes.CDLL = Timed
                    for i in range(14):
                        start = time.perf_counter_ns()
                        result = point.call(p,e,773 if alternating and i%2 else 298)
                        totals.append(time.perf_counter_ns()-start)
                finally:
                    ctypes.CDLL = native_load
                assert len(native_ns) == len(totals)
                series = (totals, native_ns, np.subtract(totals,native_ns))
                output.writerow([n,z,mode,alternating,*[statistics.median(x[2:])/1000 for x in series]])
