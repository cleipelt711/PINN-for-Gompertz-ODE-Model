#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 21 20:53:53 2025

@author: connorleipelt
"""

# Here is a code I've created with the help of ChatGPT that implements a PINN
# using collocation to approximate a Gompertz ODE Model from the paper of mice.

# Note that we have 4 layers with 50 neurons each and the physics loss is
# a combination of fitting the ODE, data difference, and initial condtion

# Start with imports:
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import time


# Set up the code that it can run on a GPU if available:
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(123)
np.random.seed(123)


# Next we create the class for our PINN:
class PINN_Gompertz(nn.Module):
    # Then we set up the initialization:
    def __init__(self,layers):
        #Set up the overview to initialize everything:
        super().__init__()
        # Set up the linears as our module list:
        self.linears = nn.ModuleList()
        # Make so the layers connect from one to the next:
        for i in range(len(layers) - 1):
            self.linears.append(nn.Linear(layers[i], layers[i+1]))
        
        # Then we define the activation function:
        self.activation = nn.Tanh()
        
        # Now we initialize the weights in small quantities to avoid explosion:
        # Also all of the bias values are starting at zero:
        for layer in self.linears:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
      
            
    # Now we setup the forward function:
    # This function does a lot, it loops through the layers doing the heavy lifting of computing
    # all of the weights and doing a full connection between each old neuron to all of the neurons in the next layer.
    # Along with creating the output:
    def forward(self, t):
        # setup for to device if needed:
        t = t.to(device)
        # Note that our shape for the input is just t:
        x=t
        for layer in self.linears[:-1]:
            x = self.activation(layer(x))
        out = self.linears[-1](x)
        return out 
        

# Now we want to make our C_{2}(t) function, which is a summation of decaying exponentials with Heaviside activation
def make_C2_function(dose_times, dose_amounts, k_elim, V_d):
    # Set these inputs as torch tensors to avoid any problems:
    dose_times_torch = torch.as_tensor(dose_times, dtype=torch.float32).flatten()
    dose_amounts_torch = torch.as_tensor(dose_amounts, dtype=torch.float32).flatten()
    
    def C2_func(t):
        # Note that t is a torch tensor:
        total = torch.zeros_like(t)
        t_device = t.device
        times = dose_times_torch.to(t_device)
        amounts = dose_amounts_torch.to(t_device)
        for t_d, A in zip(times, amounts):
            total += (A / V_d) * torch.exp(-k_elim * (t - t_d)) * ( t >= t_d).float()
        return total
    return C2_func


# For cleanliness we compute the beginning of the first term and call it alpha
# This is due to it being just a combination of parameters:
def compute_alpha(theta_g, tau_g, T_0):
    val = np.log(np.log(theta_g / T_0) / np.log(theta_g / (2 * T_0)) ) / tau_g
    return float(val)

        

# After all of this, the next thing is to define our physics loss:
def physics_loss(net, t_collocation, C2_func, alpha, theta_g, k_eff, C_2thr):
    # Some set up notes:
    """
    Parameters:
        net          : PINN model
        t_collocation: torch tensor of time points for enforcing physics
        C2_func      : predefined C2(t) function
        alpha, theta_g, k_eff, C_2thr : model parameters
    """
    
    # Now we start by setting up our point collocations for the time and
    # making sure that PyTorch knows it will need to perform AD on it for dT/dt
    t_collocation = t_collocation.to(device)
    t_collocation.requires_grad_(True)
    
    # compute our NN function:
    T_NN = net(t_collocation)
    
    # Get dT/dt with autograd:
    dT_dt = torch.autograd.grad(T_NN, t_collocation, grad_outputs=torch.ones_like(T_NN), create_graph=True)[0]
    
    # Compute C_{2}(t):
    C2_t = C2_func(t_collocation)
    
    # Compute our Heaviside activation function:
    H = (C2_t - C_2thr >= 0).float()
    
    # Compute the L part of the Gompertz model:
    L = k_eff * (C2_t - C_2thr) * H * T_NN
    
    # We compute the RHS of the ODE:
    # Also, put fail-safe in case NN starts off with negative T:
    safe_T = torch.clamp(T_NN, min=1e-8)
    rhs = alpha * safe_T * torch.log(theta_g / safe_T) - L
    
    # We then get our residual by subtracting the RHS to the LHS:
    residual = dT_dt - rhs
    
    # Lastly, we calculate the mean squared residual loss for our physics loss:
    # torch.mean(residual**2) takes each element, squares them, 
    # then takes the mean of those
    loss_phys = torch.mean(residual**2)
    return loss_phys


# Next we add a quick data loss function:
def data_loss(net, t_data, T_data):
    # Get our NN function:
    T_NN = net(t_data)
    
    # Then we return the mean squared error between 
    # the predicted tumor volume from the actual recorded tumor volume:
    return torch.mean((T_NN - T_data)**2)

    
# Then we need to add an initial condition loss:
def IC_loss(net, T_0):
    # For peace of mind we can make the T_0 a tensor:
    T_0 = torch.tensor([[T_0]], dtype=torch.float32).to(device)
    # Need to get the value of our approx NN at t=0:
    t_0_setup = torch.tensor([[0.0]], dtype=torch.float32, requires_grad=True).to(device)
    T_NN_0 = net(t_0_setup)
    return torch.mean((T_NN_0 - T_0)**2)


# Finally, we create the total loss function:
def total_loss(net, t_collocation, t_data, T_data, C2_func, alpha, theta_g, k_eff, C_2thr, T_0, w_phys=1.0, w_data=1.0, w_IC=1.0):
    L_phys = physics_loss(net, t_collocation, C2_func, alpha, theta_g, k_eff, C_2thr)
    L_data = data_loss(net, t_data, T_data)
    L_IC = IC_loss(net, T_0)
    
    total = w_phys * L_phys + w_data * L_data + w_IC * L_IC
    return total, L_phys, L_data, L_IC


# Now we get onto training the PINN:
def train_PINN(net, optimizer, n_epochs, t_collocation, t_data, T_data, C2_func, alpha, theta_g, k_eff, C_2thr, T_0, w_phys=1.0, w_data=1.0, w_IC=1.0, print_every=1000):
    
    # Train the network:
    net.train()
    
    # Keep track of the losses:
    history = {"total": [], "phys": [], "data": [], "IC": []}
    
    # Set up the optimizer:
    for epoch in range(n_epochs):
        
        # Initialize optimizer:
        optimizer.zero_grad()
        
        # Compute losses:
        total, loss_phys, loss_data, loss_IC = total_loss(net, t_collocation, t_data, T_data, C2_func, alpha, theta_g, k_eff, C_2thr, T_0, w_phys, w_data, w_IC)
        
        # Compute back propogation and optimize:
        total.backward()
        optimizer.step()
        
        # Store the history for visualization:
        history["total"].append(total.item())
        history["phys"].append(loss_phys.item())
        history["data"].append(loss_data.item())
        history["IC"].append(loss_IC.item())
        
        # Print progress:
        if (epoch + 1) % print_every == 0:
            print(f"Epoch {epoch+1}/{n_epochs} | "
                  f"Total: {total.item():.4e} | "
                  f"Phys: {loss_phys.item():.4e} | "
                  f"Data: {loss_data.item():.4e} | "
                  f"IC: {loss_IC.item():.4e}")
        
    return history

# Side note: for mice with treatment we need to calculate dosage amount:
# function to calculate dosage amount from drug and weight info:
# not using tensors yet, transform to tensors at the end:
def dosage_amount_calc(weights, drug_amount):
    weight_kg = weights / 1000.0
    dosage_amount = drug_amount * weight_kg * 1e6
    return dosage_amount



# Now we set up the parameters and domain!
# Note, this PINN will initially be ran on CM37 mouse (no treatment)
# and CM41 mouse with treatment 5-FU:

 
'''    
# Universal Parameters:
# This includes the plateau size/carrying capacity
# This includes the effectiveness rate of the drug
# that we pre-determine in our C_2 function
# Note that I've decided to put the drug activation threshold in each tumor:
'''
    
# Carrying capacity/Plateau size for all tumors:
theta_g = 1e6 

# k_elim_for_C2 is the elimination rate constant for our exp decay function:
# aka how good the drug starts killing the tumor
# (same for all mice treated with 5-FU) starting with 0.1-0.3:
k_elim_for_C2 = 0.2

# V_d is the distributed volume of the drug after injection in tumor site (ml):
# Referred to as V2 in old paper     
V_d = 0.1*1e3


'''  
# CM37 Parameters (NO TREATMENT):
'''    
    
'''    
# Universal for CM 37:
    - dates
    - dosage times
    - dosage amounts
'''
    
# Dates of measurements:  
Time_CM37 = np.array([
    0, 3, 7, 10, 14, 17,
    21, 24, 28, 31, 35, 38,
    42, 45, 49, 52, 56, 59,
    62, 65, 69, 72, 76, 78
], dtype=np.float32).reshape(-1, 1)

# CM37 Dosage time:
CM37_dosage_time = [0]

# CM37 Dosage Amounts:
CM37_dosage_amount = [0]


'''
# Information for CM37 Tumor 1:
    - Volumes
    - Tau_g
    - T_0
    - k_eff
    - C_2thr
    - alpha
    - C_2 function
'''

# Volume of CM37 Tumor 1:
Volume_CM37_1 = np.array([
    1.05734512817826, 4.29427945618071, 2.82813710498522,
    4.30311514673383, 6.42532492146200, 8.40385808679081,
    34.7400876687410, 32.9032352318492, 36.8464703905686,
    64.4300841127476, 134.377518590330, 134.535474785537,
    87.7878261903194, 97.3210180119256, 132.128260248874,
    147.772649317043, 265.707876574662, 420.251808038243,
    412.169458216514, 317.361302313402, 401.904398274764,
    336.657719556933, 381.773221679249, 413.379479569847
], dtype=np.float32).reshape(-1, 1)

# CM37 Tumor 1 tumor doubling time tau_g:
CM37_tau_g_1 = 6.650

# CM37 Tumor 1 initial tumor size:
CM37_T0_1 = 1.05734512817826

# CM37 Tumor 1 drug killing rate (NO Treatment therefore 0):
CM37_keff_1 = 0

# CM37_C_2thr, threshold amount *THIS IS THE PART THAT WAS WEIRD IN THE PAPER*:
# Paper said 10*10^3 or 20*10^3, but this is way to high for their units,
# I chose 10 ng/ml:
CM37_C_2thr_1 = 10

# Compute alpha for CM37 Tumor 1:
alpha_CM37_1 = compute_alpha(theta_g, CM37_tau_g_1, CM37_T0_1)

# Compute C_2_func for CM37 Tumor 1:
C_2_func_CM37_1 = make_C2_function(CM37_dosage_time, CM37_dosage_amount, k_elim_for_C2, V_d)


'''
# Information for CM37 Tumor 2:
    - Volumes
    - Tau_g
    - T_0
    - k_eff
    - C_2thr
    - alpha
    - C_2 function
'''

# Volume of CM 37 Tumor 2:
Volume_CM37_2 = np.array([
    1.64845213386851, 2.80387144332889, 2.34896097310745,
    2.51716727369388, 3.84278385838863, 3.08751490662487,
    6.77988541741200, 4.46657543166296, 7.84237501991580,
    12.1591829727632, 17.4407196334331, 32.3509985508928,
    69.8816094818062, 108.588856856017, 143.466037519508,
    126.673962288551, 120.313125886687, 155.247129118280,
    146.129096264207, 195.686202345380, 192.095110498560,
    298.358981154917, 336.839192260304, 267.331042475290
], dtype=np.float32).reshape(-1, 1)

# CM37 Tumor 2 tumor doubling time tau_g:
CM37_tau_g_2 = 8.256

# CM37 Tumor 2 initial tumor size:
CM37_T0_2 = 1.64845213386851

# CM37 Tumor 2 drug killing rate (NO Treatment therefore 0):
CM37_keff_2 = 0

# CM37_C_2thr, threshold amount *THIS IS THE PART THAT WAS WEIRD IN THE PAPER*:
# Paper said 10*10^3 or 20*10^3, but this is way to high for their units,
# I chose 10 ng/ml:
CM37_C_2thr_2 = 10

# Compute alpha for CM37 Tumor 2:
alpha_CM37_2 = compute_alpha(theta_g, CM37_tau_g_2, CM37_T0_2)

# Compute C_2_func for CM37 Tumor 2:
C_2_func_CM37_2 = make_C2_function(CM37_dosage_time, CM37_dosage_amount, k_elim_for_C2, V_d)


'''
# Information for CM37 Tumor 3:
    - Volumes
    - Tau_g
    - T_0
    - k_eff
    - C_2thr
    - alpha
    - C_2 function
'''

# Volume of CM37 Tumor 3:
Volume_CM37_3 = np.array([
    0, 0, 0.848010046805851,
    0.806274919245178, 1.24342241735973, 0.927136642840116,
    3.04225543570564, 4.17683586296306, 4.19925054477001,
    5.85465950285933, 5.49397953348599, 5.88577224631160,
    7.60478678132267, 6.96940542672067, 14.8190770864626,
    18.0395109165764, 26.7638933681529, 30.8522663259214,
    47.9143459314166, 37.0036567210430, 27.0261948290002,
    44.1492645385703, 45.3293852602236, 38.0922949627555
], dtype=np.float32).reshape(-1, 1)

# CM37 Tumor 3 tumor doubling time tau_g:
CM37_tau_g_3 = 9.868

# CM37 Tumor 3 initial tumor size:
CM37_T0_3 = 0.848010046805851

# CM37 Tumor 3 drug killing rate (NO Treatment therefore 0):
CM37_keff_3 = 0

# CM37_C_2thr, threshold amount *THIS IS THE PART THAT WAS WEIRD IN THE PAPER*:
# Paper said 10*10^3 or 20*10^3, but this is way to high for their units,
# I chose 10 ng/ml:
CM37_C_2thr_3 = 10

# Compute alpha for CM37 Tumor 3:
alpha_CM37_3 = compute_alpha(theta_g, CM37_tau_g_3, CM37_T0_3)

# Compute C_2_func for CM37 Tumor 3:
C_2_func_CM37_3 = make_C2_function(CM37_dosage_time, CM37_dosage_amount, k_elim_for_C2, V_d)






'''
# CM41 Parameters Chemotherapy with 5-FU:
'''   
        
'''    
# Universal for CM 41:
    - dates
    - dosage times
    - weight
    - drug amount
    - dosage amount
'''
    
# Dates of measurements:  
Time_CM41 = np.array([
    0, 4, 7, 11, 14, 18, 
    21, 25, 28, 32, 35, 39,
    42, 46, 49, 52, 55, 59,
    62, 66, 68, 73, 76, 80,
    83, 87, 90, 95, 97, 102,
    108, 111, 115, 118
    ], dtype=np.float32).reshape(-1, 1)

# CM41 Dosage time:
CM41_dosage_time = np.array([
    25, 32, 39,
    46, 55, 62, 
    68, 76, 83,
    90, 95, 102
    ], dtype=np.float32).reshape(-1, 1)

# CM41 weights in grams:
CM41_weights = np.array([
    21.74, 22.01, 22.75,
    23.26, 22.72, 23.55,
    22.87, 23.14, 22.90,
    24.88, 23.63, 23.58,
    ], dtype=np.float32).reshape(-1, 1)

# CM41 Dosage Amounts in mg/kg:
CM41_drug_amount = [50]

# CM41 dosage amount:
CM41_dosage_amount = dosage_amount_calc(CM41_weights, CM41_drug_amount[0])







'''
# Information for CM41 Tumor 1:
    - Volumes
    - Tau_g
    - T_0
    - k_eff
    - C_2thr
    - alpha
    - C_2 function
'''

# Volume of CM41 Tumor 1:
Volume_CM41_1 = np.array([
    0.878996389635191, 3.26805804763647, 2.86878227442802,
    6.44116832227991, 3.16520676444380, 3.20800592228668,
    4.47244344192618, 9.57806441120787, 10.1901846574933,
    7.74757395154267, 17.5623284743031, 22.8521576984554,
    35.4933509463060, 71.9319223184681, 89.5046952308661,
    100.582502858711, 79.6921542704108, 40.4972376625088,
    41.6744219258733, 41.9782627853019, 38.5713314682931,
    39.7470244059893, 50.4665632368223, 43.1484215748283,
    41.8766525281702, 40.4240740420417, 41.3200673205974,
    32.7717433865195, 34.7679350175181, 30.3386451516282,
    30.5971711744152, 39.2034816172807, 31.7746126411338,
    39.0625034226527
], dtype=np.float32).reshape(-1, 1)

# CM41 Tumor 1 tumor doubling time tau_g:
CM41_tau_g_1 = 7.373

# CM41 Tumor 1 initial tumor size:
CM41_T0_1 = 0.878996389635191

# CM41 Tumor 1 drug killing rate:
CM41_keff_1 = 5.02*1e-5

# CM41_C_2thr, threshold amount *THIS IS THE PART THAT WAS WEIRD IN THE PAPER*:
# Paper said 10*10^3 or 20*10^3, but this is way to high for their units,
# I chose 10 ng/ml:
CM41_C_2thr_1 = 10

# Compute alpha for CM41 Tumor 1:
alpha_CM41_1 = compute_alpha(theta_g, CM41_tau_g_1, CM41_T0_1)

# Compute C_2_func for CM41 Tumor 1:
C_2_func_CM41_1 = make_C2_function(CM41_dosage_time, CM41_dosage_amount, k_elim_for_C2, V_d)



'''
# Information for CM41 Tumor 2:
    - Volumes
    - Tau_g
    - T_0
    - k_eff
    - C_2thr
    - alpha
    - C_2 function
'''

# Volume of CM41 Tumor 2:
Volume_CM41_2 = np.array([
    1.69648563110085, 2.78219073065005, 3.10395218480958,
    8.27956522041937, 15.4445405494125, 8.94011893522412,
    10.6922868720414, 19.8280523682773, 15.0212111138742,
    11.8900642558576, 12.1712682142805, 34.2409638779540,
    25.1102895459313, 24.5192148870098, 40.3031735139597,
    64.4058616770791, 44.3150529569737, 24.9396016392516,
    34.6410701369982, 18.7680141388856, 17.2785338654939,
    30.9232394806072, 36.3593895461532, 33.0243362788696,
    54.3045864381805, 47.5225233540683, 54.0691128792942,
    58.9960941054689, 79.9931659511220, 41.3796578063600,
    43.4792883147328, 50.6755557100626, 23.9702681710860,
    51.7423058939811
], dtype=np.float32).reshape(-1, 1)

# CM41 Tumor 2 tumor doubling time tau_g:
CM41_tau_g_2 = 6.574

# CM41 Tumor 2 initial tumor size:
CM41_T0_2 = 1.69648563110085

# CM41 Tumor 2 drug killing rate:
CM41_keff_2 = 7.52*1e-5

# CM41_C_2thr, threshold amount *THIS IS THE PART THAT WAS WEIRD IN THE PAPER*:
# Paper said 10*10^3 or 20*10^3, but this is way to high for their units,
# I chose 10 ng/ml:
CM41_C_2thr_2 = 10

# Compute alpha for CM41 Tumor 2:
alpha_CM41_2 = compute_alpha(theta_g, CM41_tau_g_2, CM41_T0_2)

# Compute C_2_func for CM41 Tumor 2:
C_2_func_CM41_2 = make_C2_function(CM41_dosage_time, CM41_dosage_amount, k_elim_for_C2, V_d)



'''
# Information for CM41 Tumor 3:
    - Volumes
    - Tau_g
    - T_0
    - k_eff
    - C_2thr
    - alpha
    - C_2 function
'''

# Volume of CM41 Tumor 3:
Volume_CM41_3 = np.array([
    0, 0.904771702916853, 1.81109989046063,
    5.73619975955862, 7.99458722019968, 11.5063260242119,
    17.3674785785247, 24.2777044281663, 31.9035036355972,
    38.9470877081004, 53.8453901180553, 54.7580402372157,
    57.6783823302744, 77.5769225547427, 49.3517682692090,
    68.4838627442720, 65.0850436400562, 79.0961122299053,
    85.1360971147118, 110.060247955264, 52.9086335112664,
    27.2263283600231, 31.2106199653273, 60.0860519906288,
    116.690395312355, 117.957510554918, 135.519082118710,
    107.372291972430, 129.887215950477, 215.132521710182,
    36.1781784094593, 24.8450430940743, 17.2557170598273,
    24.2385095691543
], dtype=np.float32).reshape(-1, 1)

# CM41 Tumor 3 tumor doubling time tau_g:
CM41_tau_g_3 = 3.704

# CM41 Tumor 3 initial tumor size:
CM41_T0_3 = 0.904771702916853

# CM41 Tumor 3 drug killing rate:
CM41_keff_3 = 1.16*1e-4

# CM41_C_2thr, threshold amount *THIS IS THE PART THAT WAS WEIRD IN THE PAPER*:
# Paper said 10*10^3 or 20*10^3, but this is way to high for their units,
# I chose 10 ng/ml:
CM41_C_2thr_3 = 10

# Compute alpha for CM41 Tumor 3:
alpha_CM41_3 = compute_alpha(theta_g, CM41_tau_g_3, CM41_T0_3)

# Compute C_2_func for CM41 Tumor 3:
C_2_func_CM41_3 = make_C2_function(CM41_dosage_time, CM41_dosage_amount, k_elim_for_C2, V_d)






'''
PINN Parameters:
    - layers
    - epoch
    - learning rate
    - Data into Tensors
        - time
        - volume
    - time collocation points
'''

# Architecture and training params:
layers = [1, 50, 50, 50, 50, 1]
n_epochs = 10000
learning_rate = 1e-3

# CM37 Data to Tensor form:
CM37_t_data = torch.tensor(Time_CM37, dtype=torch.float32).to(device)
CM37_1_T_data = torch.tensor(Volume_CM37_1, dtype=torch.float32).to(device)
CM37_2_T_data = torch.tensor(Volume_CM37_2, dtype=torch.float32).to(device)
CM37_3_T_data = torch.tensor(Volume_CM37_3, dtype=torch.float32).to(device)

# Time collocation points for CM37:
CM37_t_collocation = torch.linspace(0, float(Time_CM37.max()), 200, device=device).reshape(-1,1)



# CM41 Data to Tensor form:
CM41_t_data = torch.tensor(Time_CM41, dtype=torch.float32).to(device)
CM41_1_T_data = torch.tensor(Volume_CM41_1, dtype=torch.float32).to(device)
CM41_2_T_data = torch.tensor(Volume_CM41_2, dtype=torch.float32).to(device)
CM41_3_T_data = torch.tensor(Volume_CM41_3, dtype=torch.float32).to(device)

# Time collocation points for CM41:
CM41_t_collocation = torch.linspace(0, float(Time_CM41.max()), 200, device=device).reshape(-1,1)








# Set up the plot to be used:
# Now we focus on plotting our findings:
def plot_PINN_results(net, t_data, T_data, title="Tumor Growth - PINN Fit"):
    net.eval()
    with torch.no_grad():
        t_plot = torch.linspace(0, float(t_data.max()), 200, device=device).reshape(-1,1)
        T_NN = net(t_plot).cpu().numpy()
        
    plt.figure(figsize=(8,5))
    plt.scatter(t_data.cpu().numpy(), T_data.cpu().numpy(), color='red', label='Data', s=40)
    plt.plot(t_plot.cpu().numpy(), T_NN, color='blue', label='PINN Predeiction', linewidth=2)
    plt.yscale("log")
    plt.yticks([10, 100, 1000, 10000], [r"$10^1$", r"$10^2", r"$10^3", r"10^4"])
    plt.xlabel("Time (days)")
    plt.ylabel("Tumor Volume (mm^3, log10 scale)")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()



# We now FINALLY train our PINN!
# Note that we don't want this PINN to be the same throughout all the tumors
# So we create a function that resets the PINN for each new tumor:
def train_for_tumor(n_epochs, t_collocation, t_data, T_data, C2_func, alpha, k_eff, C_2thr, T_0, tumor_label, w_phys, w_data, w_IC):
    # Compile the network:
    net = PINN_Gompertz(layers).to(device)
    # Choose our optimizer, for us we've got Adam:
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    
    # Now we try to run the train PINN:
    # And we keep track of the time:
    start_time = time.time()
    history = train_PINN(net, optimizer, n_epochs, t_collocation, t_data, T_data, C2_func, alpha, theta_g, k_eff, C_2thr, T_0, w_phys, w_data, w_IC, print_every=1000)
    end_time = time.time()
    
    # Print out how long it took:
    print(f"Training for {tumor_label} completed in {end_time - start_time:.2f} seconds.")

    # Then we plot the results!
    plot_PINN_results(net, t_data, T_data, title=f"{tumor_label} - PINN Fit")
    return net, history



'''
Different type of weights on the losses:
'''
w_phys = 100.0
w_data = 100.0
w_IC = 0.01

# Now we finally run/call our code:

    
'''
Run for CM37:
'''
# CM37 Tumor 1:
CM37_net1, CM37_hist1 = train_for_tumor(n_epochs, CM37_t_collocation, CM37_t_data, CM37_1_T_data, C_2_func_CM37_1, alpha_CM37_1, CM37_keff_1, CM37_C_2thr_1, CM37_T0_1, "CM37 Tumor 1", w_phys, w_data, w_IC)

# CM37 Tumor 2:
CM37_net2, CM37_hist2 = train_for_tumor(n_epochs, CM37_t_collocation, CM37_t_data, CM37_2_T_data, C_2_func_CM37_2, alpha_CM37_2, CM37_keff_2, CM37_C_2thr_2, CM37_T0_2, "CM37 Tumor 2", w_phys, w_data, w_IC)

# CM37 Tumor 3:
CM37_net3, CM37_hist3 = train_for_tumor(n_epochs, CM37_t_collocation, CM37_t_data, CM37_3_T_data, C_2_func_CM37_3, alpha_CM37_3, CM37_keff_3, CM37_C_2thr_3, CM37_T0_3, "CM37 Tumor 3", w_phys, w_data, w_IC)



'''
Run for CM41:
'''
# CM41 Tumor 1:
CM41_net1, CM41_hist1 = train_for_tumor(n_epochs, CM41_t_collocation, CM41_t_data, CM41_1_T_data, C_2_func_CM41_1, alpha_CM41_1, CM41_keff_1, CM41_C_2thr_1, CM41_T0_1, "CM41 Tumor 1", w_phys, w_data, w_IC)

# CM41 Tumor 2:
CM41_net2, CM41_hist2 = train_for_tumor(n_epochs, CM41_t_collocation, CM41_t_data, CM41_2_T_data, C_2_func_CM41_2, alpha_CM41_2, CM41_keff_2, CM41_C_2thr_2, CM41_T0_2, "CM41 Tumor 2", w_phys, w_data, w_IC)

# CM41 Tumor 3:
CM41_net3, CM41_hist3 = train_for_tumor(n_epochs, CM41_t_collocation, CM41_t_data, CM41_3_T_data, C_2_func_CM41_3, alpha_CM41_3, CM41_keff_3, CM41_C_2thr_3, CM41_T0_3, "CM41 Tumor 3", w_phys, w_data, w_IC)





'''
Next steps:
    - possible testing of resizing to 1?
    - PCA analysis
    - try to implement predictive testing, aka run PINN on 5-10 mice,
      then test on the rest of them to see how well the PINN can do 
      with limited starting data
    - work on implementing second PINN (one with Gompertz + PK/PD models)    
'''        
        
'''
findings and notes:
    - seems that the nn is just fighting to the data pretty strictly
'''
        
        
        
        

        