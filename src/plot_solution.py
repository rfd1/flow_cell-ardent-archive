import os
import dolfinx
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)


def main(P, Vg, Ug, s, Vs, Ul):
    """
    Note: this only works if k = 1
    """
    for var, name in [(P, 'Pressure'),
                      (Vg, 'Gas Gradient'),
                      (Ug, 'Gas Velocity'),
                      (s, 'Saturation'),
                      (Vs, 'Saturation Gradient'),
                      (Ul, 'Liquid Velocity')]:

        if not isinstance(var, dolfinx.fem.Function):
            raise TypeError(f"{name} must be a dolfinx.fem.Function")
        
        V = var.function_space
        coords = V.tabulate_dof_coordinates()
        fig, ax = plt.subplots()

        ax.plot(coords[:, 1], var.x.array, 'o--')
        fig.suptitle(name)
        fig.savefig(os.path.join(PROJECT_DIR, "out", f"solution-{name}.png"))
        plt.close(fig)
