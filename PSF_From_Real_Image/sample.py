"""The sample: a liquid nanodroplet resting on a flat substrate. Exact shape + a simple 3-D plot.  Run: python sample.py"""
# External imports
import math
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt

##################################################################################################################################################################################################################
"""Exact shape of a nanodroplet resting on a flat substrate

At rest a liquid surface obeys the Young-Laplace equation: the pressure jump gamma * (1/R1 + 1/R2) equals the
hydrostatic pressure p0 + rho * g * z. Gravity only matters when the drop is comparable to the capillary length
l_c = sqrt(gamma / (rho * g)) ~ 2 mm. For the drops imaged here (20 nm - 2 um) the Bond number (R / l_c)^2 is ~1e-12 to 1e-6,
so the mean curvature is constant and the exact solution is a SPHERICAL CAP. Its contact angle with the substrate is
Young's angle theta. Line tension and disjoining pressure only matter below ~10 nm and are left out.

Coordinates: substrate at z = 0, droplet axis along z, lengths in metres."""

g = 9.80665                     # [m/s^2]

# Default droplet, used by this file and by sem_image.py
base_diameter = 1e-6            # diameter of the wetted footprint [m]
contact_angle = 70.0            # Young's contact angle [deg], > 90 gives an overhang

@dataclass(frozen=True)
class Droplet:
    base_diameter: float    # diameter of the wetted footprint (contact line) [m]
    contact_angle: float    # Young's contact angle [deg], 0 < theta < 180

    @property
    def theta(self):
        return math.radians(self.contact_angle)

    @property
    def base_radius(self):
        return self.base_diameter / 2

    @property
    def sphere_radius(self):
        """Radius a of the sphere the cap is cut from: R = a sin(theta)."""
        return self.base_radius / math.sin(self.theta)

    @property
    def height(self):
        return self.sphere_radius * (1 - math.cos(self.theta))

    @property
    def center_z(self):
        """Height of the sphere centre (negative when theta < 90 deg)."""
        return self.height - self.sphere_radius

    @property
    def widest_radius(self):
        """Largest radius seen from above: the equator when the drop overhangs (theta > 90 deg)."""
        return self.sphere_radius if self.contact_angle > 90 else self.base_radius

    @property
    def volume(self):
        a, c = self.sphere_radius, math.cos(self.theta)
        return math.pi * a**3 * (2 - 3 * c + c**3) / 3

    def bond_number(self, density=1000.0, surface_tension=0.05):
        """(R0 / l_c)^2 with R0 the radius of the sphere of equal volume. ~1e-9 here: gravity is negligible."""
        r0 = (3 * self.volume / (4 * math.pi)) ** (1 / 3)
        return density * g * r0**2 / surface_tension

    def top_height(self, x, y):
        """Height z of the surface seen from straight above at (x, y); 0 on the bare substrate.
        Under an overhang (theta > 90 deg) the beam hits the upper half of the sphere, never the substrate."""
        r2 = np.asarray(x)**2 + np.asarray(y)**2
        inside = r2 <= self.widest_radius**2
        z = np.zeros(np.broadcast(x, y).shape)
        z[inside] = self.center_z + np.sqrt(self.sphere_radius**2 - r2[inside])
        return z, inside

    def surface_normal(self, x, y, z, inside):
        """Unit normal (nx, ny, nz) of the surface seen from above: radial on the drop, +z on the substrate."""
        a = self.sphere_radius
        nx = np.where(inside, x / a, 0.0)
        ny = np.where(inside, y / a, 0.0)
        nz = np.where(inside, (z - self.center_z) / a, 1.0)
        return nx, ny, nz

    def slice_radius(self, z):
        """Radius of the horizontal cross-section at height z (0 outside the drop)."""
        z = np.asarray(z, dtype=float)
        r2 = self.sphere_radius**2 - (z - self.center_z)**2
        return np.where((z >= 0) & (z <= self.height) & (r2 > 0), np.sqrt(np.clip(r2, 0, None)), 0.0)

    def profile(self, n=200):
        """Meridian (r, z) from the apex to the contact line, for drawing."""
        phi = np.linspace(0, self.theta, n)                 # angle of the surface normal from the vertical
        return self.sphere_radius * np.sin(phi), self.center_z + self.sphere_radius * np.cos(phi)

##################################################################################################################################################################################################################
"""Making the droplet surface and plotting it in 3-D"""

def make_droplet(base_diameter=base_diameter, contact_angle=contact_angle, n_profile=60, n_around=90):
    """Droplet surface as three 2-D arrays X, Y, Z [m] (a grid over the surface), plus the Droplet object.
    Rows go from the apex down to the contact line, columns go once around the vertical axis."""
    droplet = Droplet(base_diameter, contact_angle)
    r, z = droplet.profile(n_profile)                        # meridian: radius and height from apex to contact line
    phi = np.linspace(0, 2 * np.pi, n_around)                # angle around the axis
    X = np.outer(r, np.cos(phi))
    Y = np.outer(r, np.sin(phi))
    Z = np.outer(z, np.ones_like(phi))
    return X, Y, Z, droplet

def plot_droplet(X, Y, Z, droplet=None, ax=None, show=True):
    """3-D plot of the droplet surface on the substrate, in nm, with equal axis scales so the shape is not distorted."""
    if ax is None:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(projection="3d")
    Xn, Yn, Zn = X * 1e9, Y * 1e9, Z * 1e9                  # metres -> nm
    ax.computed_zorder = False                               # draw in the order below: substrate first, drop on top

    # Substrate: a flat square at z = 0, and the contact line where the drop touches it
    half = 1.5 * np.abs(Xn).max()
    s = np.linspace(-half, half, 2)
    SX, SY = np.meshgrid(s, s)
    ax.plot_surface(SX, SY, np.zeros_like(SX), color="lightgray", alpha=0.6, zorder=0)
    ax.plot_surface(Xn, Yn, Zn, color="tab:blue", alpha=0.85, edgecolor="none", shade=True, zorder=1)
    ax.plot(Xn[-1], Yn[-1], Zn[-1], color="k", lw=1.5, label="contact line", zorder=2)

    ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_zlim(0, max(Zn.max(), 1e-12))
    ax.set_box_aspect((2 * half, 2 * half, Zn.max()))       # equal scales on all three axes
    ax.locator_params(axis="z", nbins=3)                    # a flat drop has a thin z axis: keep its ticks readable
    ax.set_xlabel("x [nm]"); ax.set_ylabel("y [nm]"); ax.set_zlabel("z [nm]")
    if droplet is not None:
        ax.set_title(f"Droplet: base {droplet.base_diameter * 1e9:.0f} nm, θ = {droplet.contact_angle:.0f}°, "
                     f"height {droplet.height * 1e9:.0f} nm")
    ax.legend(loc="upper left")
    if show:
        plt.show()
    return ax

##############################################################################################
""""Run this file"""

def main():
    """This function runs everything from this file"""
    X, Y, Z, droplet = make_droplet()
    plot_droplet(X, Y, Z, droplet)

if __name__ == "__main__":
    main() # makes sure this only runs if you run *this* file, not if this file is imported somewhere else
