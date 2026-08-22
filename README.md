# Lab-exp
#4modes analysis # orig geometry
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Read Data
# ----------------------------

data = np.loadtxt('neffvslda(orig_4modes).txt')

lam = data[:,0]
neff_all = data[:,1:5]      # Columns 2-5

mode_names = ['TM21','TE21','TM11','TE11']
colors = ['orange','green','blue','red']

c = 3e8
N = 6

freq0 = 192e12
omega0 = 2*np.pi*freq0

# Store results
lam_plot = []
neff_plot = []
lam_disp = []
k2_plot = []

# ----------------------------
# Loop over all modes
# ----------------------------

for i in range(4):

    neff = neff_all[:,i]

    omega = 2*np.pi*c/lam
    k = 2*np.pi*neff/lam

    idx = np.argsort(omega)

    omega = omega[idx]
    lam_sort = lam[idx]
    neff = neff[idx]
    k = k[idx]

    omega_shift = omega - omega0

    f = np.polyfit(omega_shift,k,N)

    f2 = np.polyder(np.polyder(f))

    omega_total = np.linspace(omega.min(),
                              omega.max(),
                              1000)

    omega_shift_total = omega_total - omega0

    lam_total = 2*np.pi*c/omega_total

    k2 = np.polyval(f2,omega_shift_total)

    idx = np.argsort(lam_total)

    lam_total = lam_total[idx]
    k2 = k2[idx]

    lam_plot.append(lam_sort)
    neff_plot.append(neff)

    lam_disp.append(lam_total)
    k2_plot.append(k2)

    # Zero dispersion wavelength

    z = np.where(np.diff(np.sign(k2)))[0]

    print('\n',mode_names[i])

    if len(z)==0:
        print("No zero dispersion point")

    else:
        for j in z:
            print(lam_total[j]*1e9,'nm')

# ----------------------------
# Integrated neff graph
# ----------------------------

plt.figure(figsize=(7,5))

for i in range(4):

    plt.plot(lam_plot[i]*1e9,
             neff_plot[i],
             color=colors[i],
             linewidth=2,
             label=mode_names[i])

    plt.scatter(lam_plot[i]*1e9,
                neff_plot[i],
                color=colors[i],
                s=10)

plt.xlabel("Wavelength (nm)")
plt.ylabel(r"$n_{eff}$")
plt.title("Effective Index")
plt.grid(True)
plt.legend()

# ----------------------------
# Integrated Dispersion graph
# ----------------------------

plt.figure(figsize=(7,5))

for i in range(4):

    plt.plot(lam_disp[i]*1e9,
             k2_plot[i]*1e27,
             linewidth=2,
             color=colors[i],
             label=mode_names[i])

plt.axhline(0,
            color='black',
            linestyle='--')

plt.xlabel("Wavelength (nm)")
plt.ylabel(r'$\beta_2$ (ps$^2$/km)')
plt.title("Group Velocity Dispersion")
plt.grid(True)
plt.legend()

plt.show()
