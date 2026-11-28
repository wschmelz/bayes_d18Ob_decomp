import os
import sys
import numpy
import scipy
import glob
import MCMC
import loess_py
import numba
import decimal
from decimal import Decimal
import matplotlib.pyplot as plt
con = decimal.getcontext()
con.prec = 100
con.Emin = -9999999999
con.Emax =  9999999999

backslash = "\\"

wkspc = str(os.getcwd()).replace(backslash,"/") + "/"

NJ_SL_GP_reg = wkspc + '04_GP_NJ_backstrip_SL.csv'
NJ_SL_GP_reg = numpy.genfromtxt(NJ_SL_GP_reg,delimiter=',')

LA_SL_LGM = wkspc + '03_Lambeck_etal_2014_LGM_SL.csv'
LA_SL_LGM = numpy.genfromtxt(LA_SL_LGM,delimiter=',')

@numba.njit
def eq_1_warm(V):
	alpha = 0.55
	C = 56.4
	del_p  = (alpha * numpy.exp((((0.9*V)-10.)/63.)**2.)*(100.-V)) - (C+15.)
	return del_p

@numba.njit
def eq_1_cold(V):
	alpha = 1.0
	C = 102.55
	del_p  = (alpha * numpy.exp((((0.9*V)-10.)/63.)**2.)*(100.-V)) - (C+15.)
	return del_p

@numba.njit
def eq_3_4(V_tot,V_tot_jmin1,d_SL_j,d_ice_AIS_j,V_AIS_j,V_AIS_jmin1_2,d_ice_GrIS_j,V_GrIS_j,V_GrIS_jmin1_2,d_ice_LIS_j,V_LIS_j,V_LIS_jmin1_2,d_ice_EIS_j,V_EIS_j,V_EIS_jmin1_2,del_p_AIS_j,del_p_GrIS_j,del_p_LIS_j,del_p_EIS_j,SL_jmin1,d18O_sw_jmin1):
	V_oc = 3700. + 65.1
	if V_tot > 0:
		delta_ice = ((d_ice_AIS_j*V_AIS_j) + (d_ice_GrIS_j*V_GrIS_j) + (d_ice_LIS_j*V_LIS_j) + (d_ice_EIS_j*V_EIS_j))/V_tot
	else:
		delta_ice = -15.

	dVol = (V_tot - V_tot_jmin1)
	if numpy.abs(dVol) > 0:

		del_p_j = (
			(numpy.abs(V_AIS_j - V_AIS_jmin1_2) * del_p_AIS_j) +
			(numpy.abs(V_GrIS_j - V_GrIS_jmin1_2) * del_p_GrIS_j) +
			(numpy.abs(V_LIS_j - V_LIS_jmin1_2) * del_p_LIS_j) +
			(numpy.abs(V_EIS_j - V_EIS_jmin1_2) * del_p_EIS_j)
		) / numpy.abs(dVol)

		ocean_vol_jmin1 = V_oc - V_tot_jmin1
		ocean_vol_j = V_oc - V_tot

		delta_w = ((dVol * del_p_j * -1.0) + (ocean_vol_jmin1 * d18O_sw_jmin1)) / ocean_vol_j

	else:
		delta_w = d18O_sw_jmin1 * 1.0

	return delta_ice,delta_w

@numba.njit
def eq_5(d_SL_j,V_AIS_jmin1,z_min):
	go = 0
	if (0. < (7.3 + (-1.*(d_SL_j/2.)))) & ((7.3 + (-1.*(d_SL_j/2.))) <= 7.3 ):
		V_AIS_j = 57.8 + (-1.*d_SL_j/2.)

		go = 1
	elif (0. >= 7.3 + (-1.*(d_SL_j/2.))) & (d_SL_j <= 65.1):
		V_AIS_j = 57.8 - d_SL_j + 7.3

		go = 1
	elif (65.1< d_SL_j) :
		V_AIS_j = 0.0

		go = 1
	else:
		V_AIS_jmin1 = 57.8

		V_AIS_j = V_AIS_jmin1 + ((-1.*z_min)/125.)*15.*(((-1.*d_SL_j)/z_min)**2.)

	return V_AIS_j

@numba.njit
def eq_5_warm(d_SL_j,V_AIS_jmin1,z_min):

	go = 0
	if (0. < (7.3 + (-1.*(d_SL_j/2.)))) & ((7.3 + (-1.*(d_SL_j/2.))) <= 7.3 ):
		V_AIS_j = 57.8 + (-1.*d_SL_j/2.)
		go = 1
	elif (0. >= 7.3 + (-1.*(d_SL_j/2.))) & (d_SL_j <= 65.1):
		V_AIS_j = 57.8 - d_SL_j + 7.3
		go = 1
	elif (65.1< d_SL_j) :
		V_AIS_j = 0.0
		go = 1
	else:
		V_AIS_jmin1 = 57.8
		V_AIS_j_tmp = V_AIS_jmin1 + ((-1.*z_min)/125.)*15.*(((-1.*d_SL_j)/z_min)**2.)
		V_GrIS_j_tmp = eq_6(d_SL_j,V_GrIS_jmin1=7.3,z_min=-125)
		V_EIS_j_tmp = eq_10_11(d_SL_j,z_min)

		V_TOT_o = V_AIS_j_tmp + V_GrIS_j_tmp + V_EIS_j_tmp

		LIS_now = eq_8_9(d_SL_j,V_TOT_o,z_min)

		V_AIS_j = V_AIS_j_tmp + V_EIS_j_tmp + LIS_now

		if V_AIS_j > 72.25:
			V_AIS_jmin1 = 72.25

			V_AIS_j = V_AIS_jmin1 + ((-1.*z_min)/125.)*15.*(((-1.*d_SL_j)/z_min)**2.)

	return V_AIS_j

@numba.njit
def eq_6(d_SL_j,V_GrIS_jmin1,z_min):

	if (0. < 7.3 + (-1.*(d_SL_j/2.))) & (7.3 + (-1.*(d_SL_j/2.)) <= 7.3):
		V_GrIS_j = 7.3 + (-1.*(d_SL_j/2.))
	elif (0. >= 7.3 + (-1.*(d_SL_j/2.))):
		V_GrIS_j = 0.0
	else:

		V_GrIS_jmin1 = 7.3

		V_GrIS_j = V_GrIS_jmin1 + ((-1.*z_min)/125.)*5.*(((-1.*d_SL_j)/z_min)**2.)

	return V_GrIS_j

@numba.njit
def eq_7(d_SL_j,z_min):

	G_j = 1.-(0.5*numpy.exp(1))**(20.*d_SL_j/(-1.*z_min))

	return G_j

@numba.njit
def eq_8_9(d_SL_j,V_TOT_o,z_min):

	V_LIS_j = (-1. * d_SL_j) - (V_TOT_o - 65.1)
	if V_LIS_j < 0.0:
		V_LIS_j = 0.0

	return V_LIS_j

@numba.njit
def eq_10_11(d_SL_j,z_min):

	if ((-1.*d_SL_j) > 0.):
		V_sj = ( (-1.*d_SL_j) * (((-1.*z_min)/125)*(70+35.))/((-1.*z_min))) - (eq_7(d_SL_j,z_min) * ((-1.*z_min)/125.)*70.*((-1.*d_SL_j)/(-1.*z_min)))

	else:
		V_sj = (-1.*d_SL_j* (((-1.*z_min)/125)*(70.+35.))/(-1.*z_min))

	if (V_sj >= 0) & (V_sj <= ((-1.*z_min)/125.)*35.):
		V_EIS_j = V_sj * 1.0
	elif (V_sj < 0.):
		V_EIS_j = 0.0
	else:
		V_EIS_j = (-1.*z_min*(35.))/(125.)

	if V_EIS_j < 0 :
		V_EIS_j = 0

	return V_EIS_j

@numba.njit
def eq_10_11_warm(d_SL_j,z_min):

	V_EIS_j = 0
	V_AIS_j_tmp = eq_5_warm(d_SL_j,V_AIS_jmin1=57.8,z_min=-125.)

	if V_AIS_j_tmp >= 72.25:
		V_EIS_j = eq_10_11(d_SL_j+14.498635987172062,z_min)
		if V_EIS_j < 0.0:
			V_EIS_j = 0.0
	return V_EIS_j

@numba.njit
def eq_1_cold_vector(V_vals,N_POINTS):

	F_VALS_GLOBAL_COLD = numpy.zeros(N_POINTS)
	for i in range(V_vals.size):
		F_VALS_GLOBAL_COLD[i] = eq_1_cold(V_vals[i])
	return F_VALS_GLOBAL_COLD

@numba.njit
def eq_1_warm_vector(V_vals,N_POINTS):

	F_VALS_GLOBAL_WARM = numpy.zeros(N_POINTS)
	for i in range(V_vals.size):
		F_VALS_GLOBAL_WARM[i] = eq_1_warm(V_vals[i])
	return F_VALS_GLOBAL_WARM

@numba.njit
def eq_12_14(V_ice_sheet,V_ice_sheet_jmin1,del_ice_sheet_jmin1,type_is,T_jmin1,warm_cold,warm_cold2):

	a_netj = V_ice_sheet - V_ice_sheet_jmin1

	if a_netj <= 0.0:
		del_ice_sheet_j = del_ice_sheet_jmin1
		del_p_j = del_ice_sheet_j * 1.0

	else:
		N_POINTS = int(a_netj*2.)
		if N_POINTS < 3:
			N_POINTS = 3
		V_vals = numpy.linspace(V_ice_sheet_jmin1, V_ice_sheet, N_POINTS)

		if type_is == 0:

			if (T_jmin1 >= warm_cold):
				f_vals = eq_1_warm_vector(V_vals,N_POINTS)

			elif (warm_cold2 <= T_jmin1 < warm_cold):

				f_vals1 = eq_1_cold_vector(V_vals,N_POINTS)
				f_vals2 = eq_1_warm_vector(V_vals,N_POINTS)

				frac = (T_jmin1 - warm_cold2) / (warm_cold - warm_cold2)
				f_vals = ((1.0 - frac)*f_vals1) + (frac*f_vals2)

			else:
				f_vals = eq_1_cold_vector(V_vals,N_POINTS)

		elif type_is == 1:
			f_vals = eq_1_cold_vector(V_vals,N_POINTS)
		else:
			f_vals = eq_1_warm_vector(V_vals,N_POINTS)
			
		diff = V_vals[1:] - V_vals[:-1]
		sums = f_vals[1:] + f_vals[:-1]
		integral_value = 0.5 * numpy.sum(sums * diff)

		del_p_j = integral_value / numpy.abs(V_ice_sheet - V_ice_sheet_jmin1)

		dVol = V_ice_sheet - V_ice_sheet_jmin1
		if V_ice_sheet > 1e-4:
			del_ice_sheet_j = ((dVol * del_p_j) + (V_ice_sheet_jmin1*del_ice_sheet_jmin1))/V_ice_sheet
		else:
			del_ice_sheet_j = -15.

	return del_ice_sheet_j,del_p_j

@numba.njit
def SL_model_1step(d_SL_j,V_AIS_jmin1_2,V_GrIS_jmin1_2,V_LIS_jmin1_2,V_EIS_jmin1_2,d_ice_AIS_jmin1,d_ice_GrIS_jmin1,d_ice_LIS_jmin1,d_ice_EIS_jmin1,warm_cold,warm_cold2,T_jmin1,T_j_LT1,SL_jmin1,d18O_sw_jmin1):

	z_min = -125.
	V_AIS_jmin1 = V_AIS_jmin1_2 * 1.0
	V_GrIS_jmin1 = V_GrIS_jmin1_2 * 1.0
	NH_subs = 0.0

	if (T_jmin1 >= warm_cold):
		V_AIS_j = eq_5_warm(d_SL_j,V_AIS_jmin1,z_min)
		V_GrIS_j = eq_6(d_SL_j,V_GrIS_jmin1,z_min)
		V_EIS_j = eq_10_11_warm(d_SL_j,z_min)
		V_Tot_o = V_AIS_j + V_GrIS_j + V_EIS_j
		V_LIS_j = eq_8_9(d_SL_j,V_Tot_o,z_min)

	elif (warm_cold2 <= T_jmin1 < warm_cold):

		V_AIS_j_warm = eq_5_warm(d_SL_j,V_AIS_jmin1,z_min)
		V_GrIS_j_warm = eq_6(d_SL_j,V_GrIS_jmin1,z_min)
		V_EIS_j_warm = eq_10_11_warm(d_SL_j,z_min)
		V_Tot_o_warm = V_AIS_j_warm + V_GrIS_j_warm + V_EIS_j_warm
		V_LIS_j_warm = eq_8_9(d_SL_j,V_Tot_o_warm,z_min)

		V_AIS_j_cold = eq_5(d_SL_j,V_AIS_jmin1,z_min)
		V_GrIS_j_cold = eq_6(d_SL_j,V_GrIS_jmin1,z_min)
		V_EIS_j_cold = eq_10_11(d_SL_j,z_min)
		V_Tot_o_cold = V_AIS_j_cold + V_GrIS_j_cold + V_EIS_j_cold
		V_LIS_j_cold = eq_8_9(d_SL_j,V_Tot_o_cold,z_min)

		frac = (T_jmin1 - warm_cold2) / (warm_cold - warm_cold2)
		V_AIS_j = ((1.0 - frac)*V_AIS_j_cold) + (frac*V_AIS_j_warm)
		V_GrIS_j = ((1.0 - frac)*V_GrIS_j_cold) + (frac*V_GrIS_j_warm)
		V_EIS_j = ((1.0 - frac)*V_EIS_j_cold) + (frac*V_EIS_j_warm)
		V_Tot_o = V_AIS_j + V_GrIS_j + V_EIS_j
		V_LIS_j = eq_8_9(d_SL_j,V_Tot_o,z_min)

	else:

		V_AIS_j = eq_5(d_SL_j,V_AIS_jmin1,z_min)
		V_GrIS_j = eq_6(d_SL_j,V_GrIS_jmin1,z_min)
		V_EIS_j = eq_10_11(d_SL_j,z_min)
		V_Tot_o = V_AIS_j + V_GrIS_j + V_EIS_j
		V_LIS_j = eq_8_9(d_SL_j,V_Tot_o,z_min)


	d_SL_2 =-1. * ((V_AIS_j - 57.8) + (V_GrIS_j - 7.3) + V_LIS_j + V_EIS_j)

	V_tot = V_AIS_j + V_GrIS_j + V_LIS_j + V_EIS_j

	V_tot_jmin1 = V_AIS_jmin1_2 + V_GrIS_jmin1_2 + V_LIS_jmin1_2 + V_EIS_jmin1_2

	d_ice_AIS_j,del_p_AIS_j = eq_12_14(V_AIS_j,V_AIS_jmin1_2,d_ice_AIS_jmin1,0,T_jmin1,warm_cold,warm_cold2)
	d_ice_GrIS_j,del_p_GrIS_j = eq_12_14(V_GrIS_j,V_GrIS_jmin1_2,d_ice_GrIS_jmin1,1,T_jmin1,warm_cold,warm_cold2)
	d_ice_LIS_j,del_p_LIS_j = eq_12_14(V_LIS_j,V_LIS_jmin1_2,d_ice_LIS_jmin1,2,T_jmin1,warm_cold,warm_cold2)
	d_ice_EIS_j,del_p_EIS_j = eq_12_14(V_EIS_j,V_EIS_jmin1_2,d_ice_EIS_jmin1,3,T_jmin1,warm_cold,warm_cold2)

	delta_ice_j,d_delta_w_j = eq_3_4(V_tot,V_tot_jmin1,d_SL_j,d_ice_AIS_j,V_AIS_j,V_AIS_jmin1_2,d_ice_GrIS_j,V_GrIS_j,V_GrIS_jmin1_2,d_ice_LIS_j,V_LIS_j,V_LIS_jmin1_2,d_ice_EIS_j,V_EIS_j,V_EIS_jmin1_2,del_p_AIS_j,del_p_GrIS_j,del_p_LIS_j,del_p_EIS_j,SL_jmin1,d18O_sw_jmin1)

	if V_AIS_j == 0 or d_ice_AIS_j > -15:
		d_ice_AIS_j = -15.
	if V_GrIS_j == 0 or d_ice_GrIS_j > -15:
		d_ice_GrIS_j = -15.
	if V_LIS_j == 0  or d_ice_LIS_j > -15:
		d_ice_LIS_j = -15.
	if V_EIS_j == 0  or d_ice_EIS_j > -15:
		d_ice_EIS_j = -15.

	d_ice_AIS_jmin1 = d_ice_AIS_j * 1.0
	d_ice_GrIS_jmin1 = d_ice_GrIS_j * 1.0
	d_ice_LIS_jmin1 = d_ice_LIS_j * 1.0
	d_ice_EIS_jmin1 = d_ice_EIS_j * 1.0

	return d_SL_2\
	,V_AIS_j,V_GrIS_j,V_LIS_j,V_EIS_j\
	,d_ice_AIS_j,d_ice_GrIS_j,d_ice_LIS_j,d_ice_EIS_j\
	,delta_ice_j,d_delta_w_j, NH_subs

@numba.njit
def GEO_SEA_L(d18O_oc_j,d18O_oc_jmin1,d18O_sw_jmin1,T_jmin1,c1,SL_jmin1,p1 ,p2 ,SL_break ,p3 ,p4 ,T_break,SL_min,T_min,T_j_LT1, SL_j_LT1,d18O_ice_free):

	SL_jmin1_tmp = SL_jmin1 * 1.0
	if SL_jmin1_tmp < SL_break:
		SL_jmin1_tmp = SL_break * 1.0

	a1 =p1 * (numpy.log(SL_jmin1_tmp-SL_break+1.) + p2)


	T_jmin1_tmp = T_jmin1 * 1.0
	if T_jmin1_tmp < T_break:
		T_jmin1_tmp = T_break * 1.0
	b1 = p3 * (numpy.log(T_jmin1_tmp-T_break+1.) + p4)

	d1 = c1 * (a1 * b1)

	e1 = -16.1/4.76
	f1 = (1.+(d1/4.76)) * d18O_oc_j
	g1 = (d1/4.76) * d18O_oc_jmin1
	h1 = T_jmin1/4.76
	i1 = 0.27

	ret_val1 = e1 + f1 - g1 + h1 + i1

	if (SL_jmin1>=65.1) & (ret_val1<d18O_sw_jmin1):
		ret_val1 = d18O_sw_jmin1 * 1.0

	ret_val2 = 16.1 - (4.76*(d18O_oc_j - (ret_val1 - 0.27)))

	return ret_val1,ret_val2


@numba.njit
def sl_search_jit(
	SL_vals,
	output_sl_tmp,
	V_AIS_jmin1_2,
	V_GrIS_jmin1_2,
	V_LIS_jmin1_2,
	V_EIS_jmin1_2,
	d_ice_AIS_jmin1,
	d_ice_GrIS_jmin1,
	d_ice_LIS_jmin1,
	d_ice_EIS_jmin1,
	warm_cold,
	warm_cold2,
	T_jmin1,
	T_j_LT,
	SL_jmin1,
	d18O_sw_jmin1
	):

	for n2 in range(0,len(SL_vals)):

		if -125 <= SL_vals[n2] <= 65.1:

			d_SL_2\
			,V_AIS_j,V_GrIS_j,V_LIS_j,V_EIS_j\
			,d_ice_AIS_j,d_ice_GrIS_j,d_ice_LIS_j,d_ice_EIS_j\
			,delta_ice_j,d_delta_w_j, NH_subs\
			= SL_model_1step(SL_vals[n2],V_AIS_jmin1_2,V_GrIS_jmin1_2,V_LIS_jmin1_2,V_EIS_jmin1_2,d_ice_AIS_jmin1,d_ice_GrIS_jmin1,d_ice_LIS_jmin1,d_ice_EIS_jmin1,warm_cold,warm_cold2,T_jmin1,T_j_LT,SL_jmin1,d18O_sw_jmin1)

			output_sl_tmp[n2,1] = d_delta_w_j * 1.0

		else:
			output_sl_tmp[n2,1] = numpy.nan

	return output_sl_tmp

def _bayfox_alpha_t(temperature_c, salinity, ph):
    """Literal NumPy port of bayfoxm alphaT.m; input pH is seawater scale.
    Broadcasting is allowed; no random error is included in theoretical alpha.
    """
    temp=numpy.asarray(temperature_c,dtype=float)+273.15
    sal=numpy.asarray(salinity,dtype=float)
    ph=numpy.asarray(ph,dtype=float)
    a1=13.41910*numpy.sqrt(sal)+0.0331*sal-5.33e-5*sal*sal
    b1=-530.12300*numpy.sqrt(sal)-6.1030*sal
    c1=-2.06950*numpy.sqrt(sal)
    pk10=-126.34048+6320.813/temp+19.568224*numpy.log(temp)
    pk1=pk10+a1+b1/temp+c1*numpy.log(temp)
    k1=10.**(-pk1)
    a2=21.0894*numpy.sqrt(sal)+0.1248*sal-3.687e-4*sal*sal
    b2=-772.4830*numpy.sqrt(sal)-20.0510*sal
    c2=-3.3336*numpy.sqrt(sal)
    pk20=-90.18333+5143.692/temp+14.613358*numpy.log(temp)
    pk2=pk20+a2+b2/temp+c2*numpy.log(temp)
    k2=10.**(-pk2)
    k1p=10.**(-2.98)
    dic=2.0e-3
    h=10.**(-ph)
    co2s=dic/(1+k1/h+k1*k2/h/h)
    co2=co2s/(k1p+1)
    h2co3=k1p*co2
    co2=co2s-h2co3
    hco3=dic/(1+h/k1+k2/h)
    co3=dic/(1+h/k2+h*h/k1/k2)
    v=2*co2+3*(h2co3+hco3+co3)
    zd=2*co2/v
    za=3*h2co3/v
    zb=3*hco3/v
    zc=3*co3/v
    ad=numpy.exp((2.52e6/temp/temp+12.12)/1000)
    ab=numpy.exp((2.59e6/temp/temp+1.89)/1000)
    ac=numpy.exp((2.39e6/temp/temp-2.70)/1000)
    aa=1.0400
    r_water=2.e-3
    rd=ad*r_water/(1+ad*r_water)
    ra=aa*r_water/(1+aa*r_water)
    rb=ab*r_water/(1+ab*r_water)
    rc=ac*r_water/(1+ac*r_water)
    total=rd*zd+ra*za+rb*zb+rc*zc
    return (total/(1-total))/r_water

def pH_corr_bayfox(pH, T_C, S, pH_ref=8.16):
	"""Mean BAYFOX effect (per mil VPDB); subtract from observed calcite.

	Seawater pH scale. No random scatter or pressure correction.
	Source: bayfoxm 8b93740408fb043c4dc94d4c18756328fe0eee40.
	"""
	return 970.01 * (_bayfox_alpha_t(T_C, S, pH) - _bayfox_alpha_t(T_C, S, pH_ref))

d18O_LR_SL_tmp = wkspc + "02_d18Ob_LR04.csv"
d18O_LR_SL_tmp = numpy.genfromtxt(d18O_LR_SL_tmp,delimiter=",")

d18O_LR_SL_x = numpy.arange(0,3000+100,100)

d18O_LR_SL = numpy.zeros((len(d18O_LR_SL_x),2))

f_d18O_LR_SL = scipy.interpolate.interp1d(d18O_LR_SL_tmp[:,1] * 1.0,(-8.4*(d18O_LR_SL_tmp[:,2]**2.)) + (6.8*d18O_LR_SL_tmp[:,2]) + 65.1)

d18O_LR_SL[:,0] = d18O_LR_SL_x * 1.0
d18O_LR_SL[:,1] = f_d18O_LR_SL(d18O_LR_SL[:,0])

w1 = numpy.where(d18O_LR_SL[:,0]<3000)[0]
d18O_LR_SL = d18O_LR_SL[w1,:]

#@numba.njit
def Eq_7b(MgCa_corr,eq_type):


	if eq_type == 'a':
		temp = (MgCa_corr - 1.36) / 0.106

	if eq_type == 'b':
		temp = (MgCa_corr - 1.27) / 0.242

	return temp

H_val =0.7

T_GP_reg = wkspc + "01_GP_MgCa_Pacific_DST.csv"
T_GP_reg = numpy.genfromtxt(T_GP_reg,delimiter=",")

Cramer_T_GR = numpy.zeros((len(T_GP_reg[:,0]),3))
Cramer_T_GR[:,0] = T_GP_reg[:,0]
Cramer_T_GR[:,1] = T_GP_reg[:,3]
Cramer_T_GR[:,2] = T_GP_reg[:,4]

d18O_SL_2024 = wkspc + "00_d18Ob_Pacific_splice.csv"
d18O_SL_2024 = numpy.genfromtxt(d18O_SL_2024,delimiter=",")

new_t = numpy.flipud(numpy.arange(0,numpy.max(d18O_SL_2024[:,0]),1.))
new_t_special = numpy.linspace(0,numpy.max(new_t),3300,endpoint=True)
f_d18O = scipy.interpolate.interp1d(d18O_SL_2024[:,0],d18O_SL_2024[:,1])
new_d18O = f_d18O(new_t)

d18O_SL_2024_LOESS = loess_py.loess(d18O_SL_2024[:,0],new_t,new_d18O,2,5,2)
residuals = numpy.abs(d18O_SL_2024[:,1] - d18O_SL_2024_LOESS)
q_99 =  numpy.quantile(numpy.abs(d18O_SL_2024[:,1] - d18O_SL_2024_LOESS ),0.997)
w_outlier = numpy.where(residuals >= q_99)[0]
w_nonoutlier = numpy.where(residuals < q_99)[0]

print ("number of outliers",len(w_outlier))
print ("percentage of outliers",len(w_outlier)/len(d18O_SL_2024[:,1]))

f_d18O = scipy.interpolate.interp1d(d18O_SL_2024[w_nonoutlier,0],d18O_SL_2024[w_nonoutlier,1])
new_d18O = f_d18O(new_t)
new_d18O = loess_py.loess(new_t,new_t,new_d18O,2,5,2)

new_d18O_base = new_d18O.copy() 

###############

arr = numpy.genfromtxt(
    "Meckler_pH.csv",
    delimiter=",",
    names=True,
    dtype=None,
    encoding="utf-8",
    autostrip=True,
    invalid_raise=False,
)

age  = arr["age"].astype(float)
ph   = arr["pH"].astype(float)
low  = arr["pH_d11BswLow"].astype(float)
high = arr["pH_d11BswHigh"].astype(float)

lo = numpy.minimum(low, high)
hi = numpy.maximum(low, high)

i = numpy.argsort(age)
age, ph, lo, hi = age[i], ph[i], lo[i], hi[i]

new_ages = numpy.linspace(0,66,1000)

ph_i = numpy.interp(new_ages, age, ph)

lo_i = numpy.interp(new_ages, age, lo)
hi_i = numpy.interp(new_ages, age, hi)

#loess1 = loess_py.loess(new_t/1000.,new_ages,ph_i,2,5,2)

ph_loess = loess_py.loess(new_t/1000., new_ages, ph_i, 2, 5, 2)
lo_loess = loess_py.loess(new_t/1000., new_ages, lo_i, 2, 5, 2)
hi_loess = loess_py.loess(new_t/1000., new_ages, hi_i, 2, 5, 2)

BAYFOX_SALINITY = 34.7
BAYFOX_PH_REFERENCE = 8.16

T_j_out = numpy.zeros(len(new_d18O))
d18O_sw_out = numpy.zeros(len(new_d18O))
SL_j_out = numpy.zeros(len(new_d18O))
T_j_out_LT = numpy.zeros(len(new_d18O))
SL_j_out_LT = numpy.zeros(len(new_d18O))

d_SL_out = numpy.zeros(len(new_d18O))

V_AIS_j_out = numpy.zeros(len(new_d18O))
V_GrIS_j_out = numpy.zeros(len(new_d18O))
V_EIS_j_out = numpy.zeros(len(new_d18O))
V_LIS_j_out = numpy.zeros(len(new_d18O))

d_ice_AIS_j_out = numpy.zeros(len(new_d18O))
d_ice_GrIS_j_out = numpy.zeros(len(new_d18O))
d_ice_EIS_j_out = numpy.zeros(len(new_d18O))
d_ice_LIS_j_out = numpy.zeros(len(new_d18O))

delta_ice_j_out = numpy.zeros(len(new_d18O))
d_delta_w_j_out = numpy.zeros(len(new_d18O))
SL_vals = numpy.linspace(-125.,65.1,30,endpoint=True)
SL_vals2 = numpy.linspace(-125.,65.1,30,endpoint=True)
SL_vals3 = numpy.linspace(-125.,65.1,30,endpoint=True)

output_sl_tmp = numpy.zeros((len(SL_vals),2))
output_sl_tmp2 = numpy.zeros((len(SL_vals2),2))
output_sl_tmp3 = numpy.zeros((len(SL_vals3),2))
output_sl_tmp[:,0] = SL_vals
output_sl_tmp2[:,0] = SL_vals2
output_sl_tmp3[:,0] = SL_vals3
##@numba.njit
def ICE_SHEET_MODEL(params):
	global T_j_out
	global d18O_sw_out
	global SL_j_out

	global d_SL_out

	global V_AIS_j_out
	global V_GrIS_j_out
	global V_EIS_j_out
	global V_LIS_j_out

	global d_ice_AIS_j_out
	global d_ice_GrIS_j_out
	global d_ice_EIS_j_out
	global d_ice_LIS_j_out

	global delta_ice_j_out
	global d_delta_w_j_out
	global T_j_out_LT
	global SL_j_out_LT


	global output_sl_tmp
	global output_sl_tmp2
	global output_sl_tmp3

	Temp_init ,warm_cold ,e1_t ,p1 ,p2 ,SL_break ,p3 ,p4 ,T_break ,d18O_ice_free ,warm_cold2 ,var_ph1 = params

	if var_ph1 == 0:
		ph = ph_loess * 1.0
	if var_ph1 < 0:
		ph = ph_loess + ((ph_loess - lo_loess) * var_ph1)
	if var_ph1 > 0:
		ph = ph_loess + ((hi_loess - ph_loess) * var_ph1)	

	delta = numpy.empty_like(new_d18O_base)
	new_d18O = numpy.empty_like(new_d18O_base)
	bayfox_T_prior = numpy.empty_like(new_d18O_base)
	bayfox_T_prior[0] = Temp_init
	delta[0] = pH_corr_bayfox(ph[0], Temp_init, BAYFOX_SALINITY, BAYFOX_PH_REFERENCE)
	new_d18O[0] = new_d18O_base[0] - delta[0]
	SL_min,T_min = 0.0,0.0
	stdev = 0.0

	t_out = new_t * 0.0
	T_j_out = T_j_out * 0.0
	d18O_sw_out =d18O_sw_out * 0.0
	SL_j_out = SL_j_out*0.0

	T_j_out_LT = T_j_out_LT*0.0
	SL_j_out_LT = SL_j_out_LT*0.0
	d_SL_out = d_SL_out*0.0

	V_AIS_j_out = V_AIS_j_out * 0.0
	V_GrIS_j_out = numpy.zeros(len(new_d18O))
	V_EIS_j_out = V_EIS_j_out * 0.0
	V_LIS_j_out = V_LIS_j_out * 0.0

	d_ice_AIS_j_out = d_ice_AIS_j_out * 0.0
	d_ice_GrIS_j_out = d_ice_GrIS_j_out * 0.0
	d_ice_EIS_j_out = d_ice_EIS_j_out * 0.0
	d_ice_LIS_j_out = d_ice_LIS_j_out * 0.0

	delta_ice_j_out = delta_ice_j_out * 0.0
	d_delta_w_j_out = d_delta_w_j_out * 0.0

	output_sl_tmp[:,1] = output_sl_tmp[:,1] * 0.0
	t_out[0] = new_t[0]

	for n in range(1,len(new_d18O)):
		t = new_t[n]
		T_C_prior = Temp_init if n == 1 else T_jmin1
		bayfox_T_prior[n] = T_C_prior
		delta[n] = pH_corr_bayfox(ph[n], T_C_prior, BAYFOX_SALINITY, BAYFOX_PH_REFERENCE)
		new_d18O[n] = new_d18O_base[n] - delta[n]
		d18O_oc_j = new_d18O[n]
		d18O_oc_jmin1 = new_d18O[n-1]

		if n == 1:

			T_jmin1 = Temp_init * 1.0
			T_j_LT = T_jmin1 * 1.0
			SL_vals = numpy.linspace(-125.,65.1,30,endpoint=True)
			output_sl_tmp[:,0] = SL_vals
			d18O_sw_jmin1  = 0.27 + (((16.1 - T_jmin1) - (4.76 * d18O_oc_jmin1))/(-4.76))

			T_j_out[n-1] = Temp_init
			d18O_sw_out[n-1] = d18O_sw_jmin1

			V_AIS_jmin1_2 = 0.0 * 1.0
			V_GrIS_jmin1_2 = 0.0  * 1.0
			V_LIS_jmin1_2 = 0.0  * 1.0
			V_EIS_jmin1_2 = 0.0  * 1.0
			V_NH_subs_jmin1_2 = V_LIS_jmin1_2 + V_EIS_jmin1_2

			d_ice_AIS_jmin1 = -15.
			d_ice_GrIS_jmin1 = -15.
			d_ice_LIS_jmin1 = -15.
			d_ice_EIS_jmin1 = -15.

			output_sl_tmp = sl_search_jit(
				SL_vals,
				output_sl_tmp,
				V_AIS_jmin1_2,
				V_GrIS_jmin1_2,
				V_LIS_jmin1_2,
				V_EIS_jmin1_2,
				d_ice_AIS_jmin1,
				d_ice_GrIS_jmin1,
				d_ice_LIS_jmin1,
				d_ice_EIS_jmin1,
				warm_cold,
				warm_cold2,
				T_jmin1,
				T_j_LT,
				65.1,
				d18O_ice_free)

			w_nan_int = numpy.where(numpy.isnan(output_sl_tmp[:,1])==False)[0]
			d18O_sw_j = d18O_sw_jmin1 * 1.0
			if numpy.nanmax(output_sl_tmp[w_nan_int,1]) >= d18O_sw_j >= numpy.nanmin(output_sl_tmp[w_nan_int,1]):
				
				SL_interp2 = scipy.interpolate.interp1d(output_sl_tmp[w_nan_int,1],output_sl_tmp[w_nan_int,0])
				new_SL_tmp = SL_interp2(d18O_sw_j)

				SL_vals2 = numpy.linspace(new_SL_tmp-0.5,new_SL_tmp+0.5,30,endpoint=True)

				output_sl_tmp2[:,0] = SL_vals2
				output_sl_tmp2 = sl_search_jit(
					SL_vals2,
					output_sl_tmp2,
					V_AIS_jmin1_2,
					V_GrIS_jmin1_2,
					V_LIS_jmin1_2,
					V_EIS_jmin1_2,
					d_ice_AIS_jmin1,
					d_ice_GrIS_jmin1,
					d_ice_LIS_jmin1,
					d_ice_EIS_jmin1,
					warm_cold,
					warm_cold2,
					T_jmin1,
					T_j_LT,
					65.1,
					d18O_ice_free)

				w_nan_int = numpy.where(numpy.isnan(output_sl_tmp2[:,1])==False)[0]
				if numpy.nanmax(output_sl_tmp2[w_nan_int,1]) >= d18O_sw_j >= numpy.nanmin(output_sl_tmp2[w_nan_int,1]):

					SL_interp3 = scipy.interpolate.interp1d(output_sl_tmp2[w_nan_int,1],output_sl_tmp2[w_nan_int,0])
					new_SL = SL_interp3(d18O_sw_j)

				elif (d18O_sw_j <= numpy.nanmin(output_sl_tmp2[w_nan_int,1])):
					counter = 0.
					stop = 0
					while (d18O_sw_j <= numpy.nanmin(output_sl_tmp2[w_nan_int,1]) and numpy.nanmax(SL_vals2)< 65.1) and (stop == 0):
						ref_tmp = numpy.max(SL_vals2)
						ref_tmp2 = ref_tmp + 1.0
						if ref_tmp2 > 65.1:
							ref_tmp2 = 65.1
						SL_vals2 = numpy.linspace(ref_tmp,ref_tmp2,30,endpoint=True)

						output_sl_tmp3[:,0] = SL_vals2
						output_sl_tmp3 = sl_search_jit(
							SL_vals2,
							output_sl_tmp3,
							V_AIS_jmin1_2,
							V_GrIS_jmin1_2,
							V_LIS_jmin1_2,
							V_EIS_jmin1_2,
							d_ice_AIS_jmin1,
							d_ice_GrIS_jmin1,
							d_ice_LIS_jmin1,
							d_ice_EIS_jmin1,
							warm_cold,
							warm_cold2,
							T_jmin1,
							T_j_LT,
							65.1,
							d18O_ice_free)

						w_nan_int = numpy.where(numpy.isnan(output_sl_tmp3[:,1])==False)[0]
						if numpy.nanmax(output_sl_tmp3[w_nan_int,1]) >= d18O_sw_j >= numpy.nanmin(output_sl_tmp3[w_nan_int,1]):
							SL_interp3 = scipy.interpolate.interp1d(output_sl_tmp3[w_nan_int,1],output_sl_tmp3[w_nan_int,0])
							new_SL = SL_interp3(d18O_sw_j)
							counter = 0.
							stop = 1
						else:
							counter = 1.

					if counter == 1.:
						d18O_sw_j = numpy.nanmin(output_sl_tmp3[w_nan_int,1])
						new_SL = 65.1
						T_j = 16.1 - (4.76*(d18O_oc_j - (d18O_sw_j - 0.27)))
						T_jmin1 = T_j * 1.0
				elif numpy.nanmax(output_sl_tmp2[w_nan_int,1]) <= d18O_sw_j:
					counter = 0.
					stop = 0
					while (d18O_sw_j >= numpy.nanmax(output_sl_tmp2[w_nan_int,1]) and numpy.nanmin(SL_vals2)> -125) and (stop == 0):
						ref_tmp = numpy.min(SL_vals2)
						ref_tmp2 = ref_tmp - 1.0
						if ref_tmp2 < -125:
							ref_tmp2 = -125
						SL_vals2 = numpy.linspace(ref_tmp2,ref_tmp,30,endpoint=True)

						output_sl_tmp3[:,0] = SL_vals2
						output_sl_tmp3 = sl_search_jit(
							SL_vals2,
							output_sl_tmp3,
							V_AIS_jmin1_2,
							V_GrIS_jmin1_2,
							V_LIS_jmin1_2,
							V_EIS_jmin1_2,
							d_ice_AIS_jmin1,
							d_ice_GrIS_jmin1,
							d_ice_LIS_jmin1,
							d_ice_EIS_jmin1,
							warm_cold,
							warm_cold2,
							T_jmin1,
							T_j_LT,
							65.1,
							d18O_ice_free)

						w_nan_int = numpy.where(numpy.isnan(output_sl_tmp3[:,1])==False)[0]
						if numpy.nanmax(output_sl_tmp3[w_nan_int,1]) >= d18O_sw_j >= numpy.nanmin(output_sl_tmp3[w_nan_int,1]):
							SL_interp3 = scipy.interpolate.interp1d(output_sl_tmp3[w_nan_int,1],output_sl_tmp3[w_nan_int,0])
							new_SL = SL_interp3(d18O_sw_j)
							counter = 0.
							stop = 1
						else:
							counter = 1.

					if counter == 1.:
						d18O_sw_j = numpy.nanmax(output_sl_tmp3[w_nan_int,1])
						new_SL = -125.
						T_j = 16.1 - (4.76*(d18O_oc_j - (d18O_sw_j - 0.27)))
						T_jmin1 = T_j * 1.0
			elif d18O_sw_j <= numpy.nanmin(output_sl_tmp[w_nan_int,1]):

				new_SL = 65.1
				d18O_sw_j = numpy.min(output_sl_tmp[w_nan_int,1])
				T_j = 16.1 - (4.76*(d18O_oc_j - (d18O_sw_j - 0.27)))
				T_jmin1 = T_j * 1.0

			elif numpy.nanmax(output_sl_tmp[w_nan_int,1]) <= d18O_sw_j:

				new_SL = -125.
				d18O_sw_j = numpy.max(output_sl_tmp[w_nan_int,1])
				T_j = 16.1 - (4.76*(d18O_oc_j - (d18O_sw_j - 0.27)))
				T_jmin1 = T_j * 1.0


			SL_j_LT = new_SL * 1.0
			SL_jmin1 = new_SL * 1.0
			T_j_LT = T_jmin1 * 1.0

			d_SL_2\
			,V_AIS_j,V_GrIS_j,V_LIS_j,V_EIS_j\
			,d_ice_AIS_j,d_ice_GrIS_j,d_ice_LIS_j,d_ice_EIS_j\
			,delta_ice_j,d_delta_w_j, NH_subs\
			= SL_model_1step(new_SL,V_AIS_jmin1_2,V_GrIS_jmin1_2,V_LIS_jmin1_2,V_EIS_jmin1_2,d_ice_AIS_jmin1,d_ice_GrIS_jmin1,d_ice_LIS_jmin1,d_ice_EIS_jmin1,warm_cold,warm_cold2,T_jmin1,T_j_LT,SL_jmin1,d18O_sw_jmin1)

			d_delta_w_j_out[n-1] = d_delta_w_j
			V_AIS_jmin1_2 = V_AIS_j * 1.0
			V_GrIS_jmin1_2 = V_GrIS_j  * 1.0
			V_LIS_jmin1_2 = V_LIS_j  * 1.0
			V_EIS_jmin1_2 = V_EIS_j  * 1.0
			V_NH_subs_jmin1_2 = NH_subs * 1.0

			d_ice_AIS_jmin1 = d_ice_AIS_j
			d_ice_GrIS_jmin1 = d_ice_GrIS_j
			d_ice_LIS_jmin1 = d_ice_LIS_j
			d_ice_EIS_jmin1 = d_ice_EIS_j

			SL_j_out[n-1] = new_SL
			SL_j_out_LT[n-1] = SL_j_LT
			T_j_out_LT[n-1] = T_j_LT

		d18O_sw_j,T_j = GEO_SEA_L(d18O_oc_j,d18O_oc_jmin1,d18O_sw_jmin1,T_jmin1,e1_t,SL_jmin1,p1 ,p2 ,SL_break ,p3 ,p4 ,T_break,SL_min,T_min,T_j_LT,SL_j_LT,d18O_ice_free)
		ref_new = (d18O_sw_j - d18O_sw_jmin1)

		if (ref_new == 0 and SL_jmin1 == 65.1) or d18O_sw_j<= d18O_ice_free:
			d18O_sw_j = d18O_ice_free
			new_SL = 65.1
			d_SL_2\
			,V_AIS_j,V_GrIS_j,V_LIS_j,V_EIS_j\
			,d_ice_AIS_j,d_ice_GrIS_j,d_ice_LIS_j,d_ice_EIS_j\
			,delta_ice_j,d_delta_w_j, NH_subs\
			= SL_model_1step(new_SL,V_AIS_jmin1_2,V_GrIS_jmin1_2,V_LIS_jmin1_2,V_EIS_jmin1_2,d_ice_AIS_jmin1,d_ice_GrIS_jmin1,d_ice_LIS_jmin1,d_ice_EIS_jmin1,warm_cold,warm_cold2,T_jmin1,T_j_LT,SL_jmin1,d18O_sw_jmin1)

		else:

			output_sl_tmp = sl_search_jit(
				SL_vals,
				output_sl_tmp,
				V_AIS_jmin1_2,
				V_GrIS_jmin1_2,
				V_LIS_jmin1_2,
				V_EIS_jmin1_2,
				d_ice_AIS_jmin1,
				d_ice_GrIS_jmin1,
				d_ice_LIS_jmin1,
				d_ice_EIS_jmin1,
				warm_cold,
				warm_cold2,
				T_jmin1,
				T_j_LT,
				SL_jmin1,
				d18O_sw_jmin1)

			w_nan_int = numpy.where(numpy.isnan(output_sl_tmp[:,1])==False)[0]

			if numpy.nanmax(output_sl_tmp[w_nan_int,1]) >= d18O_sw_j >= numpy.nanmin(output_sl_tmp[w_nan_int,1]):
				type1 = "s1"
				SL_interp2 = scipy.interpolate.interp1d(output_sl_tmp[w_nan_int,1],output_sl_tmp[w_nan_int,0])
				new_SL_tmp = SL_interp2(d18O_sw_j)

				SL_vals2 = numpy.linspace(new_SL_tmp-0.5,new_SL_tmp+0.5,30,endpoint=True)

				output_sl_tmp2[:,0] = SL_vals2
				output_sl_tmp2 = sl_search_jit(
					SL_vals2,
					output_sl_tmp2,
					V_AIS_jmin1_2,
					V_GrIS_jmin1_2,
					V_LIS_jmin1_2,
					V_EIS_jmin1_2,
					d_ice_AIS_jmin1,
					d_ice_GrIS_jmin1,
					d_ice_LIS_jmin1,
					d_ice_EIS_jmin1,
					warm_cold,
					warm_cold2,
					T_jmin1,
					T_j_LT,
					SL_jmin1,
					d18O_sw_jmin1)

				w_nan_int = numpy.where(numpy.isnan(output_sl_tmp2[:,1])==False)[0]
				if numpy.nanmax(output_sl_tmp2[w_nan_int,1]) >= d18O_sw_j >= numpy.nanmin(output_sl_tmp2[w_nan_int,1]):

					SL_interp3 = scipy.interpolate.interp1d(output_sl_tmp2[w_nan_int,1],output_sl_tmp2[w_nan_int,0])
					new_SL = SL_interp3(d18O_sw_j)

				elif (d18O_sw_j <= numpy.nanmin(output_sl_tmp2[w_nan_int,1])):
					counter = 0.
					stop = 0
					while (d18O_sw_j <= numpy.nanmin(output_sl_tmp2[w_nan_int,1]) and numpy.nanmax(SL_vals2)< 65.1) and (stop == 0):
						ref_tmp = numpy.max(SL_vals2)
						ref_tmp2 = ref_tmp + 1.0
						if ref_tmp2 > 65.1:
							ref_tmp2 = 65.1
						SL_vals2 = numpy.linspace(ref_tmp,ref_tmp2,30,endpoint=True)

						output_sl_tmp3[:,0] = SL_vals2
						output_sl_tmp3 = sl_search_jit(
							SL_vals2,
							output_sl_tmp3,
							V_AIS_jmin1_2,
							V_GrIS_jmin1_2,
							V_LIS_jmin1_2,
							V_EIS_jmin1_2,
							d_ice_AIS_jmin1,
							d_ice_GrIS_jmin1,
							d_ice_LIS_jmin1,
							d_ice_EIS_jmin1,
							warm_cold,
							warm_cold2,
							T_jmin1,
							T_j_LT,
							SL_jmin1,
							d18O_sw_jmin1)

						w_nan_int = numpy.where(numpy.isnan(output_sl_tmp3[:,1])==False)[0]
						if numpy.nanmax(output_sl_tmp3[w_nan_int,1]) >= d18O_sw_j >= numpy.nanmin(output_sl_tmp3[w_nan_int,1]):
							SL_interp3 = scipy.interpolate.interp1d(output_sl_tmp3[w_nan_int,1],output_sl_tmp3[w_nan_int,0])
							new_SL = SL_interp3(d18O_sw_j)
							stop = 1
							counter = 0.
						else:
							counter = 1.

					if counter == 1.:
						d18O_sw_j = numpy.nanmin(output_sl_tmp3[w_nan_int,1])
						new_SL = 65.1
						T_j = 16.1 - (4.76*(d18O_oc_j - (d18O_sw_j - 0.27)))
						T_jmin1 = T_j * 1.0
				elif numpy.nanmax(output_sl_tmp2[w_nan_int,1]) <= d18O_sw_j:
					counter = 0.
					stop = 0
					while (d18O_sw_j >= numpy.nanmax(output_sl_tmp2[w_nan_int,1]) and numpy.nanmin(SL_vals2)> -125) and (stop == 0):
						ref_tmp = numpy.min(SL_vals2)
						ref_tmp2 = ref_tmp - 1.0
						if ref_tmp2 < -125:
							ref_tmp2 = -125
						SL_vals2 = numpy.linspace(ref_tmp2,ref_tmp,30,endpoint=True)
						output_sl_tmp3[:,0] = SL_vals2
						output_sl_tmp3 = sl_search_jit(
							SL_vals2,
							output_sl_tmp3,
							V_AIS_jmin1_2,
							V_GrIS_jmin1_2,
							V_LIS_jmin1_2,
							V_EIS_jmin1_2,
							d_ice_AIS_jmin1,
							d_ice_GrIS_jmin1,
							d_ice_LIS_jmin1,
							d_ice_EIS_jmin1,
							warm_cold,
							warm_cold2,
							T_jmin1,
							T_j_LT,
							SL_jmin1,
							d18O_sw_jmin1)

						w_nan_int = numpy.where(numpy.isnan(output_sl_tmp3[:,1])==False)[0]

						if numpy.nanmax(output_sl_tmp3[w_nan_int,1]) >= d18O_sw_j >= numpy.nanmin(output_sl_tmp3[w_nan_int,1]):
							SL_interp3 = scipy.interpolate.interp1d(output_sl_tmp3[w_nan_int,1],output_sl_tmp3[w_nan_int,0])


							new_SL = SL_interp3(d18O_sw_j)
							counter = 0.
							stop = 1
						else:
							counter = 1.

					if counter == 1.:
						d18O_sw_j = numpy.nanmax(output_sl_tmp3[w_nan_int,1])
						new_SL = -125.
						T_j = 16.1 - (4.76*(d18O_oc_j - (d18O_sw_j - 0.27)))
						T_jmin1 = T_j * 1.0
			elif d18O_sw_j <= numpy.nanmin(output_sl_tmp[w_nan_int,1]):
				type1 = "s2"
				new_SL = 65.1
				d18O_sw_j = numpy.min(output_sl_tmp[w_nan_int,1])
				T_j = 16.1 - (4.76*(d18O_oc_j - (d18O_sw_j - 0.27)))
				T_jmin1 = T_j * 1.0

			elif numpy.nanmax(output_sl_tmp[w_nan_int,1]) <= d18O_sw_j:
				type1 = "s3"
				new_SL = -125.
				d18O_sw_j = numpy.max(output_sl_tmp[w_nan_int,1])
				T_j = 16.1 - (4.76*(d18O_oc_j - (d18O_sw_j - 0.27)))
				T_jmin1 = T_j * 1.0

			d_SL_2\
			,V_AIS_j,V_GrIS_j,V_LIS_j,V_EIS_j\
			,d_ice_AIS_j,d_ice_GrIS_j,d_ice_LIS_j,d_ice_EIS_j\
			,delta_ice_j,d_delta_w_j, NH_subs\
			= SL_model_1step(new_SL,V_AIS_jmin1_2,V_GrIS_jmin1_2,V_LIS_jmin1_2,V_EIS_jmin1_2,d_ice_AIS_jmin1,d_ice_GrIS_jmin1,d_ice_LIS_jmin1,d_ice_EIS_jmin1,warm_cold,warm_cold2,T_jmin1,T_j_LT,SL_jmin1,d18O_sw_jmin1)

		T_j = 16.1 - (4.76*(d18O_oc_j - (d_delta_w_j - 0.27)))

		V_AIS_j_out[n] = V_AIS_j
		V_GrIS_j_out[n] = V_GrIS_j
		V_LIS_j_out[n] = V_LIS_j
		V_EIS_j_out[n] = V_EIS_j

		d_ice_AIS_j_out[n] = d_ice_AIS_j
		d_ice_GrIS_j_out[n] = d_ice_GrIS_j
		d_ice_LIS_j_out[n] = d_ice_LIS_j
		d_ice_EIS_j_out[n] = d_ice_EIS_j

		delta_ice_j_out[n] = delta_ice_j
		d_delta_w_j_out[n] = d_delta_w_j 

		V_AIS_jmin1_2 = V_AIS_j * 1.0
		V_GrIS_jmin1_2 = V_GrIS_j  * 1.0
		V_LIS_jmin1_2 = V_LIS_j  * 1.0
		V_EIS_jmin1_2 = V_EIS_j  * 1.0
		V_NH_subs_jmin1_2 = NH_subs * 1.0

		d_ice_AIS_jmin1 = d_ice_AIS_j
		d_ice_GrIS_jmin1 = d_ice_GrIS_j
		d_ice_LIS_jmin1 = d_ice_LIS_j
		d_ice_EIS_jmin1 = d_ice_EIS_j

		SL_j = new_SL * 1.0

		if SL_j > 65.1:
			SL_j = 65.1

		t_out[n] = t
		T_j_out[n] = T_j


		if n<50:

			T_j_LT  = T_j  * 1.0
			SL_j_LT = SL_j * 1.0

		d18O_sw_out[n] = d_delta_w_j
		SL_j_out[n] = SL_j

		T_jmin1 = T_j * 1.0
		d18O_sw_jmin1 = d_delta_w_j * 1.0
		SL_jmin1 = SL_j * 1.0

		T_j_out_LT[n] = T_j_LT
		SL_j_out_LT[n] = SL_j_LT

	T_interp = scipy.interpolate.interp1d(new_t,T_j_out)
	w_temp_window = numpy.where(Cramer_T_GR[:,0]<56000)[0][::100]

	T_j_out_compare = loess_py.loess(Cramer_T_GR[w_temp_window,0],new_t,T_j_out,10,2.0 * (1000000./1000.),2)

	SL_interp = scipy.interpolate.interp1d(new_t,SL_j_out)
	SL_j_out_compare = SL_interp(d18O_LR_SL[:,0])

	w_SL_LT_window = numpy.where(NJ_SL_GP_reg[:,0]<66000)[0][::16]
	SL_j_out_compare_LT = loess_py.loess(NJ_SL_GP_reg[w_SL_LT_window,0],new_t,SL_j_out,10,2.0 * (1000000./1000.),2)

	SL_LA_window = numpy.arange(0,36,6)
	SL_LA_window = numpy.append(SL_LA_window,21)
	SL_interp_LA = scipy.interpolate.interp1d(LA_SL_LGM[:,0],LA_SL_LGM[:,1])
	SL_interp_LA_err= scipy.interpolate.interp1d(LA_SL_LGM[:,0],LA_SL_LGM[:,2])

	SL_LA_out_compare = SL_interp_LA(SL_LA_window)
	SL_LA_out_compare_err = SL_interp_LA_err(SL_LA_window)

	out_LGM_comp = numpy.zeros((len(SL_LA_window),3))
	out_LGM_comp[:,0] = SL_interp(SL_LA_window)
	out_LGM_comp[:,1] = SL_LA_out_compare
	out_LGM_comp[:,2] = SL_LA_out_compare_err

	NJ_GMSL_data = NJ_SL_GP_reg[w_SL_LT_window,1]

	d_temp_comp = numpy.gradient(T_j_out, t_out)
	d_SL_comp = numpy.gradient(SL_j_out, t_out)

	d_match = numpy.ones(len(d_temp_comp))
	w1_d_match = numpy.where(((d_temp_comp>0) & (d_SL_comp<0)) | (d_temp_comp<0) & (d_SL_comp>0))[0]
	d_match[w1_d_match] = 0.0

	T_j_out_LT_tmp  = loess_py.loess(new_t_special,t_out[::10],T_j_out[::10] ,2,2.0 * (1000000./1000.),2)
	SL_j_out_LT_tmp = loess_py.loess(new_t_special,t_out[::10],SL_j_out[::10],2,2.0 * (1000000./1000.),2)

	T_j_out_LT_interp = scipy.interpolate.interp1d(new_t_special,T_j_out_LT_tmp)
	T_j_out_LT = T_j_out_LT_interp(t_out)

	SL_j_out_LT_interp = scipy.interpolate.interp1d(new_t_special,SL_j_out_LT_tmp)
	SL_j_out_LT = SL_j_out_LT_interp(t_out)

	d_temp_comp2 = numpy.gradient(T_j_out_LT, t_out)
	d_SL_comp2 = numpy.gradient(SL_j_out_LT, t_out)

	d_match2 = numpy.ones(len(d_temp_comp2))
	w1_d_match2 = numpy.where(((d_temp_comp2>0) & (d_SL_comp2<0)) | (d_temp_comp2<0) & (d_SL_comp2>0))[0]
	d_match2[w1_d_match2] = 0.0

	d_match3 = numpy.ones(len(d_temp_comp))
	w1_d_match3 = numpy.where((d_match<1) | (d_match2<1))[0]
	d_match3[w1_d_match3] = 0.0
	d_match = numpy.mean(d_match3)

	NHS_ice = V_LIS_j_out + V_EIS_j_out

	w_palneo = numpy.where((t_out >= 16. * (1000000./1000.)) & (t_out <= 52. * (1000000./1000.)))[0]

	NGS_icemean = numpy.mean(NHS_ice[w_palneo])

	w_icefree = numpy.where(SL_j_out==65.1)[0]
	w_t_present = numpy.where(t_out==0.)[0]

	if len(w_icefree) > 0:

		d18Osw_mean = numpy.mean(d18O_sw_out[w_icefree])

	if len(w_icefree) == 0:
		d18Osw_mean = d18O_sw_out[w_icefree]

	d18Osw_pres = d18O_sw_out[w_t_present]

	global bayfox_last_params, bayfox_pH_out, bayfox_delta_out, bayfox_corrected_d18O_out, bayfox_T_prior_out
	bayfox_last_params = numpy.array(params, copy=True)
	bayfox_pH_out = ph.copy()
	bayfox_delta_out = delta.copy()
	bayfox_corrected_d18O_out = new_d18O.copy()
	bayfox_T_prior_out = bayfox_T_prior.copy()

	return T_j_out_compare, SL_j_out_compare, SL_j_out_compare_LT, NJ_GMSL_data, T_j_out, SL_j_out,V_AIS_j_out,V_GrIS_j_out,V_LIS_j_out,V_EIS_j_out,d_ice_AIS_j_out,d_ice_GrIS_j_out,d_ice_LIS_j_out,d_ice_EIS_j_out,d_delta_w_j_out, out_LGM_comp, d_match, NGS_icemean, d18Osw_pres

							  #([0         ,1       ,2    ,3   ,4   ,5        ,6   ,7   ,8       ,9    ,10     ,11  ])
						      #([Temp_init ,SL_init ,e1_t ,p1  ,p2  ,SL_break ,p3  ,p4  ,T_break ,H    ,SL_min,T_min])
theta_guess_orig = numpy.array ([9.0       ,7.     ,-2.,0.2,0.4  ,-75.     ,0.2 ,0.3 ,-0.05   ,-0.93  , 2.5, 0.])
theta_guess =      numpy.array ([9.0       ,7.     ,-2.,0.2,0.4  ,-75.     ,0.2 ,0.3 ,-0.05   ,-0.93  , 2.5, 0.])
theta_priors =     numpy.array ([1.5       ,1.0     , 2.0 ,1. ,1.   ,25.      ,1.  ,1.  ,2.5     ,0.0125, 3. , 0.25])*2.

bound__low_1  = -numpy.inf * numpy.ones_like(theta_guess)
bound__high_1 =  numpy.inf * numpy.ones_like(theta_guess)

#  index: parameter_name
#    0   : Temp_init
bound__low_1[0]  = 0.0
bound__high_1[0] = 15.0

#    1   : warm_cold
bound__low_1[1]  = 6.25
bound__high_1[1] = 10.

#    2   : e1_t
bound__low_1[2]  = -4.5
bound__high_1[2] = -0.1

#    3   : p1
bound__low_1[3]  = 0.05
bound__high_1[3] = 3.0

#    4   : p2
bound__low_1[4]  = 0.05
bound__high_1[4] = 3.0

#    5   : SL_break
bound__low_1[5]  = -200.0
bound__high_1[5] = -25.0

#    6   : p3
bound__low_1[6]  = 0.05
bound__high_1[6] = 3.0

#    7   : p4
bound__low_1[7]  = 0.05
bound__high_1[7] = 3.0

#    8   : T_break
bound__low_1[8]  = -2.75
bound__high_1[8] = 10.0

#    9   : ice free
bound__low_1[9]  = -1.2
bound__high_1[9] = -0.7

#    1   : warm_cold2
bound__low_1[10]  = 2.0
bound__high_1[10] = 5.

#    11  : var_ph1 (same pH selector as the executed BAYFOX case)
bound__low_1[11]  = -1.0
bound__high_1[11] = 1.0

bounds = [(low, high) for low, high in zip(bound__low_1, bound__high_1)]

print("Bounds:")
for i, (lo, hi) in enumerate(bounds):
    print(f"Param {i}: ({lo}, {hi})")

G_SL_err = 7.5

NJ_SL_err = 20.

T_err = 0.75

MCMC_index = 0

iter_val = str(int(sys.argv[1])).zfill(3)

# Starting vector from the DE checkpoint used for base chains 020-029.
theta_guess = numpy.array([10.229307741027611, 9.350724364625957, -0.9988263396310233, 1.3036214656309963, 2.70502697475479, -199.141857331932, 0.11054960042669326, 2.071824853046484, 9.999999873796021, -0.8721479571048195, 4.999993143259034, 0.])

stepsizes = numpy.absolute(theta_guess_orig/2.)
stepsizes[8] = 1.0/2.
stepsizes[11] = 0.1
MCMC_iters = 30000
w_temp_window = numpy.where(Cramer_T_GR[:,0]<56000)[0][::100]

training_data = Cramer_T_GR[w_temp_window,1], d18O_LR_SL[:,1]
output_matrix_A, output_matrix_A2, loglik_output = MCMC.MCMC(
	ICE_SHEET_MODEL,
	ICE_SHEET_MODEL,
	training_data,
	theta_guess,
	theta_guess_orig,
	theta_priors,
	stepsizes,
	MCMC_iters,
	bounds,
	iter_val
)