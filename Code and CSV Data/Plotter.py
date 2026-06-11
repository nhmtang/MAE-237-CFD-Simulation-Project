import matplotlib.pyplot as plt
import os
import numpy as np

Re_cells = [2,5,10,100]
CFL_vs = [0.25,0.5,0.75,1,10]
dir = os.path.dirname(os.path.realpath(__file__))
for num in range(0,len(Re_cells)):
    fig1, axs1 = plt.subplots(2,3)
    
    for cfl_index in range(0,len(CFL_vs)):
        filename1 = "Re_cell("+str(Re_cells[num])+") CFL_diffus("+str(CFL_vs[cfl_index])+") Explicit1.csv"
        data1 = np.genfromtxt(dir+'\\'+filename1, delimiter=',')
        axs1[int(cfl_index/3),cfl_index%3].plot(data1[0,:], data1[1,:], 'r--')
        axs1[int(cfl_index/3),cfl_index%3].plot(data1[0,:], data1[2,:], 'b--')
        axs1[int(cfl_index/3),cfl_index%3].legend(['T = 5', 'T = 0'])
        axs1[int(cfl_index/3),cfl_index%3].set_title('CFL_diffus: '+str(CFL_vs[cfl_index]))
    fig1.suptitle('Explicit Scheme 1, Re_cell: '+str(Re_cells[num]))

    fig2, axs2 = plt.subplots(2,3)
    
    for cfl_index in range(0,len(CFL_vs)):
        filename2 = "Re_cell("+str(Re_cells[num])+") CFL_diffus("+str(CFL_vs[cfl_index])+") Explicit2.csv"
        data2 = np.genfromtxt(dir+'\\'+filename2, delimiter=',')
        axs2[int(cfl_index/3),cfl_index%3].plot(data2[0,:], data2[1,:], 'r--')
        axs2[int(cfl_index/3),cfl_index%3].plot(data2[0,:], data2[2,:], 'b--')
        axs2[int(cfl_index/3),cfl_index%3].legend(['T = 5', 'T = 0'])
        axs2[int(cfl_index/3),cfl_index%3].set_title('CFL_diffus: '+str(CFL_vs[cfl_index]))
    fig2.suptitle('Explicit Scheme 2, Re_cell: '+str(Re_cells[num]))

    fig3, axs3 = plt.subplots(2,3)
    
    for cfl_index in range(0,len(CFL_vs)):
        filename3 = "Re_cell("+str(Re_cells[num])+") CFL_diffus("+str(CFL_vs[cfl_index])+") Implicit1.csv"
        data3 = np.genfromtxt(dir+'\\'+filename3, delimiter=',')
        axs3[int(cfl_index/3),cfl_index%3].plot(data3[0,:], data3[1,:], 'r--')
        axs3[int(cfl_index/3),cfl_index%3].plot(data3[0,:], data3[2,:], 'b--')
        axs3[int(cfl_index/3),cfl_index%3].legend(['T = 5', 'T = 0'])
        axs3[int(cfl_index/3),cfl_index%3].set_title('CFL_diffus: '+str(CFL_vs[cfl_index]))
    fig3.suptitle('Implicit Scheme 1, Re_cell: '+str(Re_cells[num]))

    fig4, axs4 = plt.subplots(2,3)
    
    for cfl_index in range(0,len(CFL_vs)):
        filename4 = "Re_cell("+str(Re_cells[num])+") CFL_diffus("+str(CFL_vs[cfl_index])+") Implicit2.csv"
        data4 = np.genfromtxt(dir+'\\'+filename4, delimiter=',')
        axs4[int(cfl_index/3),cfl_index%3].plot(data4[0,:], data4[1,:], 'r--')
        axs4[int(cfl_index/3),cfl_index%3].plot(data4[0,:], data4[2,:], 'b--')
        axs4[int(cfl_index/3),cfl_index%3].legend(['T = 5', 'T = 0'])
        axs4[int(cfl_index/3),cfl_index%3].set_title('CFL_diffus: '+str(CFL_vs[cfl_index]))
    fig4.suptitle('Implicit Scheme 2, Re_cell: '+str(Re_cells[num]))

plt.show()