#Import scipy
import scipy as sci
#Import matplotlib and associated modules for 3D and animations
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import animation
import numpy as np
from tqdm import tqdm
import random
import os
import csv

#Define universal gravitation constant
G= 4 * (np.pi) ** 2 # AU^3 /(solar masses) * (years)^2
#Reference quantities
m_nd= 1 #solar masses, mass of the sun
r_nd= 23.4 #AU # average distance between stars in Alpha Centauri
v_nd= 2.005376e-7 * 31536000 #AU/year #relative velocity of earth around the sun
t_nd= 79.91*365*24*3600*0.51 / 31536000 #years #orbital period of Alpha Centauri
#Net constants
K1=G*m_nd/(r_nd**2*v_nd)
K2=v_nd/r_nd

sr = 0.00465047 # one solar radius in AU

#The masses will remain constant
m1=1.1 #Alpha Centauri A
m2=0.907 #Alpha Centauri B
m3=1.0 #Third Star

rad1 = 1.2175*sr
rad2 = 0.8591*sr
rad3 = sr

star_matches = ["12", "13", "23"]

reduced_mass = (m1*m2*m3)/(m1+m2+m3)
scal_scalar = 1/2

# So will these
stop_distance = 63241 #approximately one light year
collision_radii = [rad1 + rad2, rad1 + rad3, rad2 + rad3]
timeout_years = 100000
num_sims = 1000

inits = [["Alpha Centauri A", "Alpha Centauri B", "Hypothetical Sun-Sized Star", scal_scalar, timeout_years, stop_distance], [m1, m2, m3], [rad1, rad2, rad3]]

# CSV data is in the format [#, Type, Flung Stars By LightYear Separation, Flung Stars By Escape Velocity, Collided Stars, Time]

# #Define initial position vectors
# r1=[0,23.4/2,0] #AU
# r2=[23.4,0,0] #AU
# r3=[0,100,0] #AU

# v1=[0.002,0,0] #AU/year
# v2=[0,0.03,0] #AU/year
# v3=[0,-0.3,0]

# #Convert pos vectors to arrays
# r1=sci.array(r1,dtype="float64")
# r2=sci.array(r2,dtype="float64")
# r3=sci.array(r3,dtype="float64")

# #Convert velocity vectors to arrays
# v1=sci.array(v1,dtype="float64")
# v2=sci.array(v2,dtype="float64")
# v3=sci.array(v3,dtype="float64")

# #Find Centre of Mass
# r_com=(m1*r1+m2*r2+m3*r3)/(m1+m2+m3)
# #Define initial velocities

# #Find velocity of COM
# v_com=(m1*v1+m2*v2+m3*v3)/(m1+m2+m3)

def ThreeBodyEquations(t, w, G, m1, m2, m3):
    global collision
    global star_matches
    global col_stars
    global fl_dstar
    global fl_estar
    global flung
    global end_type
    r1 = w[:3]
    r2 = w[3:6]
    r3 = w[6:9]
    v1=w[9:12]
    v2=w[12:15]
    v3=w[15:18]

    # Calculate distances between bodies
    r12 = sci.linalg.norm(r2 - r1)
    r13 = sci.linalg.norm(r3 - r1)
    r23 = sci.linalg.norm(r3 - r2)

    col = check_collision2([r12, r13, r23], collision_radii)
    
    if col[0]:
        collision = True
        col_stars = star_matches[col[1]]
        fl_dstar = "NaN"
        fl_estar = "NaN"
        end_type = "Collision"
        return np.zeros_like(w)
    
    # Check the distance condition
    avg_position = (r1 + r2 + r3) / 3  # Calculate the average position
    distances = [sci.linalg.norm(r - avg_position) for r in [r1, r2, r3]]

    for d in range(len(distances)):
        if distances[d] > stop_distance:
            fl_dstar = d + 1
            col_stars = "NaN"
            fl_estar = "NaN"
            flung = True
            end_type = "Exit"
            return np.zeros_like(w)

    if check_flung(m1, m2, m3, r1, r2, r3, v1, v2, v3):
        fl_estar = distances.index(max(distances)) + 1
        fl_dstar = "NaN"
        col_stars = "NaN"
        flung = True
        end_type = "Flung"
        return np.zeros_like(w)

    dv1bydt=K1*m2*(r2-r1)/r12**3+K1*m3*(r3-r1)/r13**3
    dv2bydt=K1*m1*(r1-r2)/r12**3+K1*m3*(r3-r2)/r23**3
    dv3bydt=K1*m1*(r1-r3)/r13**3+K1*m2*(r2-r3)/r23**3
    dr1bydt=K2*v1
    dr2bydt=K2*v2
    dr3bydt=K2*v3
    derivs=sci.concatenate((dr1bydt, dr2bydt, dr3bydt, dv1bydt, dv2bydt, dv3bydt))
    return derivs

def check_collision2(rs, collision_radii):
    for i in range(len(collision_radii)):
        if rs[i] < collision_radii[i]:
            return [True, i]
    return [False, 0]

def check_flung(m1, m2, m3, r1, r2, r3, v1, v2, v3):
    com=(m1*r1+m2*r2+m3*r3)/(m1+m2+m3)
    
    escv1 = np.sqrt((2*G*(m2+m3))/(sci.linalg.norm(r1-com)))
    escv2 = np.sqrt((2*G*(m1+m3))/(sci.linalg.norm(r2-com)))
    escv3 = np.sqrt((2*G*(m1+m2))/(sci.linalg.norm(r3-com)))

    magv1 = sci.linalg.norm(v1)
    magv2 = sci.linalg.norm(v2)
    magv3 = sci.linalg.norm(v3)
    
    # Check if any of the velocities are greater than their respective escape velocities
    conditions = [magv1 > escv1, magv2 > escv2, magv3 > escv3]

    return any(conditions)

def velocity_scalar(G, me, me2, rcom, r, rm):
    global scal_scalar
    return min(np.sqrt(((G*((rm*me)/(rm+me)))/(sci.linalg.norm(r-rcom)))/np.sum(r ** 2)), np.sqrt(((G*((rm*me2)/(rm+me2)))/(sci.linalg.norm(r-rcom)))/np.sum(r ** 2))) * scal_scalar

rerolls = 0
rerolls2 = 0
num_collisions = 0
num_flung = 0
timeouts = 0

tot_col_time = 0
tot_cat_time = 0

csvData = [["#", "Type", "Flung Star By LightYear Separation", "Flung Star By Escape Velocity", "Collided Stars", "Time"]]
hundreds = []

for i in tqdm(range(int(num_sims)), desc="Randomizing the three-body problem"):
    collision = False
    col_stars = "NaN"
    fl_dstar = "NaN"
    fl_estar = "NaN"
    end_type = ""
    flung = False
    
    # We start by setting positions for each of the stars. The stars will be in a 100 AU x 100 AU x 100 AU cube 
    r1 = [random.uniform(0, 100), random.uniform(0, 100), random.uniform(0, 100)]
    
    AUapartRadius = 2.5
    # Stars cannot be within 5 AU of each other
    r2x = random.uniform(0,100)
    
    while np.abs(r1[0] - r2x) <= AUapartRadius:
        r2x = random.uniform(0,100)
        rerolls += 1
    
    r2y = random.uniform(0,100)

    while np.abs(r1[1] - r2y) <= AUapartRadius:
        r2y = random.uniform(0,100)
        rerolls += 1

    r2z = random.uniform(0,100)

    while np.abs(r1[2] - r2z) <= AUapartRadius:
        r2z = random.uniform(0,100) 
        rerolls += 1
    
    r2 = [r2x, r2y, r2z]

    r3x = random.uniform(0,100)

    while (np.abs(r1[0] - r3x) <= AUapartRadius) or (np.abs(r2[0] - r3x) <= AUapartRadius):
        r3x = random.uniform(0,100)
        rerolls2 += 1
    
    r3y = random.uniform(0,100)

    while (np.abs(r1[1] - r3y) <= AUapartRadius) or (np.abs(r2[1] - r3y) <= AUapartRadius):
        r3y = random.uniform(0,100)  
        rerolls2 += 1
    
    r3z = random.uniform(0,100)

    while (np.abs(r1[2] - r3z) <= AUapartRadius) or (np.abs(r2[2] - r3z) <= AUapartRadius):
        r3z = random.uniform(0,100)
        rerolls2 += 1

    r3 = [r3x, r3y, r3z]

    #Convert pos vectors to arrays
    r1=sci.array(r1,dtype="float64")
    r2=sci.array(r2,dtype="float64")
    r3=sci.array(r3,dtype="float64")

    r_com=(m1*r1+m2*r2+m3*r3)/(m1+m2+m3)

    #1: Generate a random point between r1 and r2 to calculate v3
    num = random.randint(0,1)
    intermediary12 = (1-num)*r1 + (num * r2)
    velDir3 = intermediary12 - r3

    s = velocity_scalar(G, m1, m2, r_com, r3, m3)
    v3 = velDir3*s

    #2: Generate a random point between r1 and r3 to calculate v2
    num = random.randint(0,1)
    intermediary13 = (1-num)*r1 + (num * r3)
    velDir2 = intermediary13 - r2

    s = velocity_scalar(G, m1, m3, r_com, r2, m2)
    v2 = velDir2*s

    #3: Generate a random point between r2 and r3 to calculate v1
    num = random.randint(0,1)
    intermediary23 = (1-num)*r2 + (num * r3)
    velDir1 = intermediary23 - r1

    s = velocity_scalar(G, m2, m3, r_com, r1, m1)
    v1 = velDir1*s

    #Convert velocity vectors to arrays
    v1=sci.array(v1,dtype="float64")
    v2=sci.array(v2,dtype="float64")
    v3=sci.array(v3,dtype="float64")

    init_params = sci.array([r1, r2, r3, v1, v2, v3])  # Initial parameters
    init_params = init_params.flatten()  # Flatten to make 1D array
    time_span = sci.linspace(0, timeout_years, timeout_years)  # 1600 years, and each frame would be 1600/(365 * 8) years, or 200 days
    # print(time_span)

    # # Run the ODE solver
    # stop_distance = 1  # Set the stop distance threshold
    # three_body_sol = sci.integrate.odeint(ThreeBodyEquations, init_params, time_span, args=(G, m1, m2, m3, stop_distance))

    solver = sci.integrate.ode(ThreeBodyEquations)
    solver.set_integrator('dopri5')
    solver.set_initial_value(init_params, time_span[0])
    solver.set_f_params(G, m1, m2, m3)

    three_body_sol = []
    yrs = 0
    for t in time_span:

        y = solver.integrate(t)
        three_body_sol.append(y)

        if collision or flung:
            yrs = np.where(time_span == t)[0][0]
            break

        # if stop_if_distance(t, y):
        #     break

    # print(f"nb: {np.where(time_span == t)}")

    if collision:
        num_collisions += 1
        tot_col_time += yrs
    elif flung:
        num_flung += 1
        tot_cat_time += yrs
    else:
        hundreds.append([r1, r2, r3, v1, v2, v3])
        timeouts += 1

    csvData.append([i, end_type, fl_dstar, fl_estar, col_stars, yrs])

    os.system("cls")
    
    print(f"number of collisions: {num_collisions}")
    print(f"number of catapults: {num_flung}")
    print(f"number of timeouts (hit {timeout_years} years of simulation time without diverging): {timeouts}")
    print("")
    if num_collisions > 0:
        print(f"avg time before collision (years): {tot_col_time / num_collisions}")
    if num_flung > 0:
        print(f"avg time before catapult (years): {tot_cat_time / num_flung}")
    print("")
    print(f"rerolls: {rerolls}")
    print(f"rerolls2: {rerolls2}")

# opening the file
with open("results2.csv", "w", newline="") as f:
    # creating the writer
    writer = csv.writer(f)
    # using writerow to write individual record one by one
    writer.writerows(csvData)

# opening the file
with open("inits2.csv", "w", newline="") as f:
    # creating the writer
    writer = csv.writer(f)
    # using writerow to write individual record one by one
    writer.writerows(inits)

with open("hundreds2.csv", "w", newline="") as f:
    # creating the writer
    writer = csv.writer(f)
    # using writerow to write individual record one by one
    writer.writerows(hundreds)