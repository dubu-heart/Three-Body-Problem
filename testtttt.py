import numpy as np
import scipy as sci

arr = [1,2,3]

x = np.array([1,2,3])
y = sci.array(arr,dtype="float64")

print(np.sum(x**2))

print(y**2)
print(np.sum(y**2))