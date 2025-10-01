import numpy
import os
import sys
import csv
import decimal
from decimal import Decimal
from decimal import Decimal
import warnings 
import time
warnings.filterwarnings("ignore")

con = decimal.getcontext()
con.prec = 100
con.Emin = -9999999999
con.Emax =  9999999999

backslash = "\\"
wkspc = str(os.getcwd()).replace(backslash,"/") + "/"

model_out_path = wkspc + "Model_output/"

d18O_SL = wkspc + "d18O_SL_3.csv"
d18O_SL = numpy.genfromtxt(d18O_SL,delimiter=",")	

new_t = numpy.flipud(numpy.arange(0,numpy.max(d18O_SL[:,0]),1.))

try:
	os.mkdir(model_out_path)
except OSError as error:
	pass

def log_lik(y,model,stdev):

	n_in = len(y)
	loglik = Decimal('0.0')
	a1 = Decimal(- ((n_in/2.)))
	a2 = Decimal(stdev**2.)
	b1 = Decimal((n_in/2.))
	b2 = Decimal(2. * numpy.pi)
	c = Decimal(numpy.sum(((y-model)**2.)/(2.*(stdev**2))))
	loglik = (a1*a2.ln()) -  (b1 * b2.ln()) - c
	-1. * float(loglik)
	return -1. * float(loglik)
	
def log_lik_vec(y,model,stdev):

	n_in = 1.
	loglik = Decimal('0.0')
	for deci in range(0,len(model)):
		a1 = Decimal(- ((n_in/2.)))
		a2 = Decimal(stdev[deci]**2.)
		b1 = Decimal((n_in/2.))
		b2 = Decimal(2. * numpy.pi)
		c = Decimal(numpy.sum(((y[deci]-model[deci])**2.)/(2.*(stdev[deci]**2))))
		d = a1 * a2.ln()
		e = b1 * b2.ln()
		f = d-e
		g = f - c
		loglik = loglik + g
		
	loglik = -1.0 * float(loglik)	
	return loglik
def log_lik_float(y,model,stdev):

	n_in = 1.
	loglik = Decimal('0.0')

	a1 = Decimal(- ((n_in/2.)))
	a2 = Decimal(stdev**2.)
	b1 = Decimal((n_in/2.))
	b2 = Decimal(2. * numpy.pi)
	c = Decimal(numpy.sum(((y-model)**2.)/(2.*(stdev**2))))
	d = a1 * a2.ln()
	e = b1 * b2.ln()
	f = d-e
	g = f - c
	loglik = loglik + g
		
	loglik = -1.0 * float(loglik)	
	return loglik

G_SL_err = 7.5

NJ_SL_err = 20.

T_err = 0.75

def MCMC(function,function_fig,training_data,theta_guess,theta_guess_orig,theta_priors,stepsizes,MCMC_iters,bounds,iter_val):
	
	file_out_1 = wkspc+"Model_output/" + f"posterior_params_{iter_val}.csv"
	file_out_2 = wkspc+"Model_output/" + f"loglik_output_{iter_val}.csv"
	file_out_3 = wkspc+"Model_output/" + f"model_output_t_SL_T_{iter_val}.csv"
	
	output_matrix_A = numpy.zeros((MCMC_iters,len(theta_guess)))
	output_matrix_A2 = numpy.zeros((MCMC_iters,len(training_data[0])))
	loglik_output = numpy.zeros((MCMC_iters,1))
	accept_output = numpy.zeros((MCMC_iters,1))
	iter_vec= numpy.arange(0,MCMC_iters,1)
	index_to_change = 0	
	t1 = float(time.time())
	for MCMC_index in range(0,MCMC_iters):

		if MCMC_index==0:

			old_theta = theta_guess * 1.0
			new_theta  = theta_guess * 1.0
			#try:
			function_out = function(new_theta)
			model_err_T = numpy.absolute(T_err * 1.0)
			model_err_SL = numpy.absolute(G_SL_err * 1.0)
			model_err_SL2 = numpy.absolute(NJ_SL_err * 1.0)
			function_out_LGM = function_out[-4]
			function_out_if = function_out[-3]
			function_out_NHS_ice = function_out[-2]
			function_out_d18Osw_pres = function_out[-1]
			
			old_loglik = log_lik_vec(new_theta,theta_guess_orig,theta_priors) +\
			log_lik(function_out[0],training_data[0],model_err_T) +\
			log_lik(function_out[1],training_data[1],model_err_SL) +\
			log_lik(function_out[2],function_out[3],model_err_SL2)	+\
			log_lik_vec(function_out_LGM[:,0],function_out_LGM[:,1],function_out_LGM[:,2])	+\
			log_lik_vec([function_out_if],[1.],[0.025])	+\
			log_lik_vec([function_out_NHS_ice],[0.],[0.25]) +\
			log_lik_vec([function_out_d18Osw_pres],[0.],[0.035])

			output_matrix_A[MCMC_index,:] = new_theta
			output_matrix_A2[MCMC_index,:] = function_out[0]
			loglik_output[MCMC_index,0] = old_loglik
			accept_output[MCMC_index,0] = 1.0
			print(old_loglik)
			
			min1 = numpy.min(function_out[0])
			pres1 = function_out[0][0]			
			
		if MCMC_index > 0:
			
			old_theta  = output_matrix_A[MCMC_index-1,:]
			old_loglik = loglik_output[MCMC_index-1,0] 
			new_theta  = old_theta * 1.
			new_theta[index_to_change] = numpy.random.normal(loc = new_theta[index_to_change], scale = stepsizes[index_to_change])
			go_time = 0
			#print (index_to_change)

			while True:
				proposed_val = numpy.random.normal(loc = old_theta[index_to_change], scale = stepsizes[index_to_change])
				
				lower_bound = bounds[index_to_change][0]
				upper_bound = bounds[index_to_change][1]

				if (proposed_val >= lower_bound) and (proposed_val <= upper_bound):
					# Accept this proposed_val
					new_theta[index_to_change] = proposed_val*1.0
					break

			index_to_change = index_to_change + 1
			
			if index_to_change == len(new_theta):
				index_to_change = 0	
			'''
			if index_to_change == 1:
				index_to_change += 1					
			'''
			try:
				function_out = function(new_theta)
				#print (function_out[0][0])
				model_err_T = numpy.absolute(T_err * 1.0)
				model_err_SL = numpy.absolute(G_SL_err * 1.0)
				model_err_SL2 = numpy.absolute(NJ_SL_err * 1.0)
				function_out_LGM = function_out[-4]
				function_out_if = function_out[-3]
				function_out_NHS_ice = function_out[-2]
				function_out_d18Osw_pres = function_out[-1]
				
				new_loglik = log_lik_vec(new_theta,theta_guess_orig,theta_priors) +\
				log_lik(function_out[0],training_data[0],model_err_T) +\
				log_lik(function_out[1],training_data[1],model_err_SL) +\
				log_lik(function_out[2],function_out[3],model_err_SL2) +\
				log_lik_vec(function_out_LGM[:,0],function_out_LGM[:,1],function_out_LGM[:,2])	+\
				log_lik_vec([function_out_if],[1.],[0.025])+\
				log_lik_vec([function_out_NHS_ice],[0.],[0.25])+\
				log_lik_vec([function_out_d18Osw_pres],[0.],[0.035])
				
				
				min1 = numpy.min(function_out[0])
				pres1 = function_out[0][0]
				#print (function_out[0][0])
			except:
				new_loglik = numpy.nan
				output_matrix_A[MCMC_index,:] = old_theta
				output_matrix_A2[MCMC_index,:] = output_matrix_A2[MCMC_index-1,:] 
				loglik_output[MCMC_index,0] = old_loglik
				accept_output[MCMC_index,0] = 0.0			
				print('break',new_theta)
			if MCMC_index == 0:
				w_95 = 99999999999.
				function_fig(old_theta)
			if MCMC_index > 0:			
				w_less9 = numpy.where(loglik_output[0:MCMC_index,0] < 99999999999.)[0]
				w_95 = numpy.min(loglik_output[w_less9,0])		
			if numpy.isnan(new_loglik) == False:
				if (new_loglik < old_loglik):
					output_matrix_A[MCMC_index,:] = new_theta
					output_matrix_A2[MCMC_index,:] = function_out[0]
					loglik_output[MCMC_index,0] = new_loglik
					accept_output[MCMC_index,0] = 1.0

					if (loglik_output[MCMC_index,0] < w_95):
						go_time = 1

				else:
					u = numpy.random.uniform(0.0,1.0)

					if (u < numpy.exp(old_loglik - new_loglik)):
						output_matrix_A[MCMC_index,:] = new_theta
						output_matrix_A2[MCMC_index,:] = function_out[0]
						loglik_output[MCMC_index,0] = new_loglik
						accept_output[MCMC_index,0] = 1.0

					else:
						output_matrix_A[MCMC_index,:] = old_theta
						output_matrix_A2[MCMC_index,:] = output_matrix_A2[MCMC_index-1,:] 
						loglik_output[MCMC_index,0] = old_loglik
						accept_output[MCMC_index,0] = 0.0

			else:
				output_matrix_A[MCMC_index,:] = old_theta
				output_matrix_A2[MCMC_index,:] = output_matrix_A2[MCMC_index-1,:] 
				loglik_output[MCMC_index,0] = old_loglik
				accept_output[MCMC_index,0] = 0.0
			
			s4 = str(numpy.round(loglik_output[MCMC_index,0],2))
			s5 = str(numpy.round(w_95,2))
			s6 = str(numpy.round(numpy.mean(accept_output[0:MCMC_index]),2))
			
			t2 = float(time.time())
			s7 = str((round((t2 - t1) / (float(MCMC_index) + 1.),2)))	
			
			sys.stdout.write("\rEnd %i of %i: lik(min): %s lik: %s acc: %s t: %s      " % (MCMC_index,MCMC_iters,s5,s4,s6, s7))

			if ((MCMC_index+1) % 1000 == 0) or (go_time == 1):

				with open(file_out_1, 'w',newline="") as csvfile2:
					writer = csv.writer(csvfile2)
					writer.writerows(output_matrix_A)					
				with open(file_out_2, 'w',newline="") as csvfile2:
					writer = csv.writer(csvfile2)
					writer.writerows(loglik_output)	
					
	with open(file_out_1, 'w',newline="") as csvfile2:
		writer = csv.writer(csvfile2)
		writer.writerows(output_matrix_A)					
	with open(file_out_2, 'w',newline="") as csvfile2:
		writer = csv.writer(csvfile2)
		writer.writerows(loglik_output)	
		
	return output_matrix_A,output_matrix_A2,loglik_output