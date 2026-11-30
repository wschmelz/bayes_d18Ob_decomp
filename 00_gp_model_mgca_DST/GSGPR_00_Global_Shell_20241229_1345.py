import os
import sys
import datetime
import re
import shutil
import time
from time import gmtime, strftime
import pandas
import glob
import requests
import numpy
from numpy import matrix
from numpy import genfromtxt
from numpy import linalg

import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

backslash = '\\'

wkspc = str(os.getcwd()).replace(backslash,"/") + "/"

print (str(__file__))

print (time.strftime("%H:%M:%S"))
'''
###THESE LINES DOWNLOAD A PYTHON SCRIPT FROM GITHUB###
######################################################

##dowload generalized psuedo-spatial GP regression 
##algoritm as a python script from Github
##remove these lines if modifying the script locally
##or they will overwrite any changes made

url = 'https://raw.githubusercontent.com/wschmelz/GSGPR_GloRegLoc/main/Scripts/GSGPR_GloRegLoc.py'
GSGPR_GloRegLoc = requests.get(url)  

with open('GSGPR_GloRegLoc_py.py', 'w') as f:
    f.write(GSGPR_GloRegLoc.text)
'''

import GSGPR_00_Global_20241229_1348

#read datafiles

filename = "00_All_MgCa_data.csv"
data_series = numpy.genfromtxt(filename, delimiter=',')	

filename = "Local_Names.csv"
loc_names_tmp = pandas.read_csv(filename, delimiter=',',header=None)			
loc_names = numpy.array(loc_names_tmp)

filename = "Reg_Names.csv"
reg_names_tmp = pandas.read_csv(filename, delimiter=',',header=None)	
reg_names = numpy.array(reg_names_tmp)

######################################################
######################################################

#GP function is:
#GSGPR_GloRegLoc_py.GP_GloRegLoc(data_series,reg_names,loc_names,glob_ID1,glob_ID2,guess_orig,stepsize_divisor,MCMC_iters,new_dt,fit)

#data_series is input data [time,value,error,ID1 Regional or Global ID,ID2 Local ID]
#reg_names is the location names relative to ID1 [ID1,region name]
#loc_names is the location names relative to ID2 [ID2,location name]
#glob_ID1 is the 'regional' identifier of the global dataseries
#glob_ID2 is the 'local' identifier of the global dataseries
#guess_orig is 13 item vector - original guess for parameters

#t is time; m is region; n is site

##x_i = G(t_i) + E_xi + w_x
##y_j,m,n = G(t_j,m_j,n_j) + R_m(t_j,m_j,n_j) + L_n(t_j,m_j,n_j) + E_y(t_j,m_j,n_j) + w_y

##G(t) = matern_G(t) + linear_G(t) + offset_G
##R(t,m) = G(t) + maternR(t,m) + linear_R_m(t,m) + offset_R(m)
##L(t,m,n) = R(t,m) + matern_L1(t,m,n) + matern_L2(t,m,n) + linear_L(t,m,n) + offset_L(m,n)

##G(t) ~ GP[0,K_G(t,t^')]
##R(t,m) ~ GP[0,K_R(t,t^';m,m^')]
##L(t,m,n) ~ GP[0,K_L(t,t^';m,m^';n,n^')]

##K_G(t,t^') = k_matern_G(t,t^') + σ_linear_G^2(t-t_0)(t^'-t_0 ) + σ_offset_G^2
##K_R(t,t^';m,m^') = K_G(t,t^') + matern_R(t,t^')*δ(m-m^') + σ_linear_R^2(t-t_0)(t^'-t_0)*δ(m-m^') + σ_offset_R^2*δ(m-m^')
##K_L_m,n(t,t^';m,m^';n,n^') = K_G(t,t^') + K_R_m(t,t^';m,m^') + matern_L1(t,t^')*δ(n-n^') + matern_L2(t,t^')*δ(n-n^') + σ_linear_L^2(t-t_0)(t^'-t_0)*δ(n-n^') + σ_offset_L^2*δ(n-n^')

###Nonlinear functions
###guess_orig[0] is amplitude parameter for global nonlinear component(matern_G; v=3/2)
###guess_orig[1] is timescale parameter for global nonlinear component(matern_G; v=3/2)
###guess_orig[2] is amplitude parameter for regional nonlinear component(matern_R; v=3/2)
###guess_orig[3] is timescale parameter for regional nonlinear component(matern_R; v=3/2)
###guess_orig[4] is amplitude parameter for local nonlinear component(matern_L1; v=3/2)
###guess_orig[5] is timescale parameter for local nonlinear component(matern_L1; v=3/2)

###Linear functions
###guess_orig[6] is offset parameter for global linear component (offset_G)
###guess_orig[7] is slope parameter for global linear component (linear_G)
###guess_orig[8] is offset parameter for regional linear component (offset_R)
###guess_orig[9] is slope parameter for regional linear component (linear_R)
###guess_orig[10] is offset parameter for local linear component (offset_L)
###guess_orig[11] is slope parameter for local linear component (linear_L)

###Error components
###guess_orig[12] is error term for data in global set (w_x)

#f_ev_iters is number of function evaluations for Nelder-Mead optimization process
#MCMC_iters is number of  iterations for MCMC process
#stepsize_divisor is a single positive floating point number
#new_dt is sample rate of plotted functions
#fit indicates whether to refit parameters: 1 is fit, 2 is use guess_orig

glob_ID1 = 0
glob_ID2 = 0

guess_orig = numpy.array([1.,10000.,1.,2000.,1.,100.,1.,1.e-4,1.e-1,1.e-6,1.e-1,1.e-6,1.])
guess_orig = numpy.array([7.0863904373e+00, 2.0000000001e+03, 3.6236512988e+00, 2.0000000000e+03, 1.4108358950e+00, 1.0000000000e+02, 2.3617268231e-03, 3.2958299720e-04, 1.9161303247e+00, 0.0000000000e+00, 1.7510032406e+00, 0.0000000000e+00, 8.8240463944e-01])

f_ev_iters = 10000
MCMC_iters = 10
stepsize_divisor=20
new_dt =  100.

GSGPR_00_Global_20241229_1348.GP_GloRegLoc(data_series,reg_names,loc_names,guess_orig,f_ev_iters,MCMC_iters,stepsize_divisor,new_dt,2)

pacific = numpy.loadtxt("output_GR.txt", delimiter=',')
pacific = pacific[(pacific[:,1] == 1) & (pacific[:,2] == 1)]
age_kyr = numpy.arange(pacific[0,0], pacific[-1,0] + 50., 50.)
pacific_50kyr = numpy.column_stack((age_kyr, numpy.ones(len(age_kyr)), numpy.ones(len(age_kyr)), numpy.interp(age_kyr, pacific[:,0], pacific[:,3]), numpy.interp(age_kyr, pacific[:,0], pacific[:,4])))
numpy.savetxt("01_GP_MgCa_Pacific_DST.csv", pacific_50kyr, fmt='%0.4f', delimiter=',')
