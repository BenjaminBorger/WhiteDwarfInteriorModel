import numpy as np
from scipy import integrate
from scipy.special import expit
from scipy.constants import m_e, c, k as k_B, hbar, m_u, gas_constant as R_const
from scipy.optimize import brentq as findroots
import matplotlib as plt
mu_e = 2

def fermi_int(kk, eta, beta):
    def integrand(t):
        return t**kk * np.sqrt(1 + 0.5*beta*t) * expit(eta - t)

    upper = max(eta, 0) + 40       
    pts = [eta] if eta > 0 else None 
    val, err = integrate.quad(integrand, 0, upper, points=pts)
    return val

def pressureWithTemperature(beta,eta):
    fermiIntegrals = fermi_int(3/2,eta,beta)+(beta/2)*fermi_int(5/2,eta,beta)
    constants = ((2**(3/2))/(3*(np.pi**2)*(hbar**3)))*(m_e**4)*(c**5)*(beta**(5/2))
    return constants*fermiIntegrals


def numberDensityOfElectrons(beta,eta):
    fermiIntegrals = fermi_int(1/2,eta,beta)+(beta)*fermi_int(3/2,eta,beta)
    constnats = ((8*np.pi*np.sqrt(2))/(2*np.pi*hbar)**3)*(m_e**3)*(c**3)*(beta**(3/2))
    return constnats*fermiIntegrals

def energyDensity(beta, eta):
    firstTerm = m_e*np.pow(c,2)*numberDensityOfElectrons(beta,eta)
    secondTermConstants = ((np.sqrt(2))/((np.pi**2)*hbar**3))*(m_e**4)*(c**5)*(beta**(5/2))
    FermiIntegrals = fermi_int(3/2,eta,beta)+(beta)*fermi_int(5/2,eta,beta)
    return firstTerm + (secondTermConstants*FermiIntegrals)


def eta_from_ne(ne, beta):
    kT = beta*m_e*c**2

    # boltzman gas 
    pref = 8*np.pi*np.sqrt(2)/(2*np.pi*hbar)**3 * (m_e*c)**3 * beta**1.5
    eta_lo = np.log(ne/(pref*np.sqrt(np.pi)/2)) 

    # high T=0K =fermi level
    pF = hbar*(3*np.pi**2*ne)**(1/3)
    eta_hi = (np.sqrt(pF**2*c**2 + m_e**2*c**4) - m_e*c**2)/kT

    g = lambda eta: numberDensityOfElectrons(beta,eta)/ne - 1   
    return findroots(g, eta_lo, eta_hi, xtol=1e-10, rtol=1e-12)




def eos(m_outer,m_inner, r_inner, T, shell_width):
    mu_e = 1.18
    beta = k_B * T / (m_e * c**2) 
    massOfShell = m_outer -m_inner
    volShell = (4/3)*np.pi*((r_inner+r_inner)**3 - r_inner**3)
    rho = massOfShell / volShell
    ne = rho/(mu_e*m_u)
    eta = eta_from_ne(ne, beta)

    #shellTemp = pressure*volShell/(R_const/T)
    return pressureWithTemperature(beta,eta),energyDensity(beta,eta), numberDensityOfElectrons(beta,eta)



def getTemp(pressure, m_outer,m_inner, r_inner, T, shell_width):
    massOfShell = m_outer -m_inner
    volShell = (4/3)*np.pi*((r_inner+r_inner)**3 - r_inner**3)
    rho = massOfShell / volShell
    ne = rho/(mu_e*m_u)
    shellTemp = pressure/(ne*k_B*T) #ideal gas

    
