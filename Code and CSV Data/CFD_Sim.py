import numpy as np
from TDMA_Solver_JIT import TDMAsolver
import numba
import math
import csv
import matplotlib.pyplot as plt
import os


'''
example use case for TDMAsolver
A = np.array([[10,2,0,0],[3,10,4,0],[0,1,7,5],[0,0,3,4]],dtype=float)   

a = np.array([3.,1,3]) #lower diagonal
b = np.array([10.,10.,7.,4.]) #diagonal
c = np.array([2.,4.,5.]) #upper diagonal
d = np.array([3,4,5,6.]) #RHS

print(TDMAsolver(a, b, c, d))
'''

a = 1
v = 10**-2

@numba.jit
def initial_cond(x_arr):
    u = np.zeros(len(x_arr))
    index = 0
    for x in x_arr:
        if (1<x) and (x<3):
            u[index] = 0.5*(1+math.cos(math.pi*(x-2)))
        index+=1
    return u

def Explicit1(cfl_v, Re_cell, t_fin):
    cfl_a = Re_cell*cfl_v
    dx = Re_cell/(a/v)
    dt = (dx**2)*cfl_v/v
    time_vec = np.arange(0,t_fin+dt,dt)
    x_vec = np.arange(0,10+dx,dx)

    u_initial = initial_cond(x_vec)
    u_current = u_initial.copy()
    u_next = u_initial.copy()

    for n in time_vec:
        for j in range(1,len(x_vec)-1):
            u_next[j] = u_current[j] - cfl_a*(u_current[j]-u_current[j-1]) + cfl_v*(u_current[j-1] - 2*u_current[j] + u_current[j+1])
        u_next[-1] = u_next[-2]
        u_current = u_next.copy()
    return np.stack((x_vec, u_next, u_initial))

def Explicit2(cfl_v, Re_cell, t_fin):
    cfl_a = Re_cell*cfl_v
    dx = Re_cell/(a/v)
    dt = (dx**2)*cfl_v/v
    time_vec = np.arange(0,t_fin+dt,dt)
    x_vec = np.arange(0,10+dx,dx)

    u_initial = initial_cond(x_vec)
    u_current = u_initial.copy()
    u_next = u_initial.copy()

    for n in time_vec:
        for j in range(1,len(x_vec)-1):
            u_next[j] = u_current[j] - (cfl_a/2)*(u_current[j+1]-u_current[j-1]) + cfl_v*(u_current[j-1] - 2*u_current[j] + u_current[j+1])
            u_next[-1] = u_next[-2]
        u_current = u_next.copy()
    return np.stack((x_vec, u_next, u_initial))

@numba.jit
def Implicit1(cfl_v, Re_cell, t_fin):
    cfl_a = Re_cell*cfl_v
    dx = Re_cell/(a/v)
    dt = (dx**2)*cfl_v/v
    time_vec = np.arange(0,t_fin+dt,dt)
    x_vec = np.arange(0,10+dx,dx)
    
    u_initial = initial_cond(x_vec)
    u_current = u_initial.copy()
    u_next = u_initial.copy()

    #initializing diagonals
    diag = np.ones(len(x_vec)-1)
    lower_diag = np.ones(len(x_vec)-2)
    upper_diag = np.ones(len(x_vec)-2)

    #assignment
    upper_diag = upper_diag*-cfl_v

    for index in range(0,len(diag)):
        if index!=(len(diag)-1):
            diag[index] = 1+cfl_a+2*cfl_v
        else:
            diag[index] = 1
    for index in range(0,len(lower_diag)):
        if index!=(len(lower_diag)-1):
            lower_diag[index] = -(cfl_a+cfl_v)
        else:
            lower_diag[index] = -1
    
    for n in time_vec:
        B = u_current[1:]
        B[0] = B[0] + (cfl_a+cfl_v)*u_current[0]
        B[-1] = 0

        dummy = TDMAsolver(lower_diag, diag, upper_diag, B)
        for j in range(1,len(u_next)):
            u_next[j] = dummy[j-1]
        u_current = u_next.copy()
    return np.stack((x_vec, u_next, u_initial))

@numba.jit
def Implicit2(cfl_v, Re_cell, t_fin):
    cfl_a = Re_cell*cfl_v
    dx = Re_cell/(a/v)
    dt = (dx**2)*cfl_v/v
    time_vec = np.arange(0,t_fin+dt,dt)
    x_vec = np.arange(0,10+dx,dx)
    
    u_initial = initial_cond(x_vec)
    u_current = u_initial.copy()
    u_next = u_initial.copy()

    #initializing diagonals
    diag = np.ones(len(x_vec)-1)
    lower_diag = np.ones(len(x_vec)-2)
    upper_diag = np.ones(len(x_vec)-2)

    #assignment
    upper_diag = upper_diag*((cfl_a/2)-cfl_v)

    for index in range(0,len(diag)):
        if index!=(len(diag)-1):
            diag[index] = 1+2*cfl_v
        else:
            diag[index] = 1
    for index in range(0,len(lower_diag)):
        if index!=(len(lower_diag)-1):
            lower_diag[index] = -((cfl_a/2)+cfl_v)
        else:
            lower_diag[index] = -1
    
    for n in time_vec:
        B = u_current[1:]
        B[0] = B[0] + ((cfl_a/2)+cfl_v)*u_current[0]
        B[-1] = 0

        dummy = TDMAsolver(lower_diag, diag, upper_diag, B)
        
        for j in range(1,len(u_next)):
            u_next[j] = dummy[j-1]
        u_current = u_next.copy()
    return np.stack((x_vec, u_next, u_initial))

if __name__ == '__main__':
    # Re_cell1 = 2
    # Re_cell2 = 5
    # Re_cell3 = 10
    # Re_cell4 = 100
    Re_cells = [2,5,10,100]

    # CFL_v1 = 0.25
    # CFL_v2 = 0.5
    # CFL_v3 = 0.75
    # CFL_v4 = 1
    # CFL_v5 = 10
    CFL_vs = [0.25,0.5,0.75,1,10]

    dir = os.path.dirname(os.path.realpath(__file__))
    for reynolds in Re_cells:
        for cfl_num in CFL_vs:
            explicit1_results = Explicit1(cfl_num, reynolds, 5)
            filename = "Re_cell("+str(reynolds)+") CFL_diffus("+str(cfl_num)+") Explicit1.csv"
            with open(dir+"\\"+filename, 'w+') as my_csv:
                csvWriter = csv.writer(my_csv,delimiter=',')
                csvWriter.writerows(explicit1_results)
            my_csv.close()

            explicit2_results = Explicit2(cfl_num, reynolds, 5)
            filename = "Re_cell("+str(reynolds)+") CFL_diffus("+str(cfl_num)+") Explicit2.csv"
            with open(dir+"\\"+filename, 'w+') as my_csv:
                csvWriter = csv.writer(my_csv,delimiter=',')
                csvWriter.writerows(explicit2_results)
            my_csv.close()

            implicit1_results = Implicit1(cfl_num, reynolds, 5)
            filename = "Re_cell("+str(reynolds)+") CFL_diffus("+str(cfl_num)+") Implicit1.csv"
            with open(dir+"\\"+filename, 'w+') as my_csv:
                csvWriter = csv.writer(my_csv,delimiter=',')
                csvWriter.writerows(implicit1_results)
            my_csv.close()

            implicit2_results = Implicit2(cfl_num, reynolds, 5)
            filename = "Re_cell("+str(reynolds)+") CFL_diffus("+str(cfl_num)+") Implicit2.csv"
            with open(dir+"\\"+filename, 'w+') as my_csv:
                csvWriter = csv.writer(my_csv,delimiter=',')
                csvWriter.writerows(implicit2_results)
            my_csv.close()
    print('Done')

    # something = Explicit1(CFL_vs[0], Re_cells[0], 5)
    # plt.figure(1)
    # plt.plot(something[0,:], something[1,:], 'r')
    # plt.plot(something[0,:], something[2,:], 'b')
    # plt.show()