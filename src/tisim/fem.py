"""Finite-element solution of div(sigma grad phi) = 0 in the layered sphere (FEniCSx 0.11, gmsh, PETSc).

Quadratic Lagrange elements on a tetrahedral mesh whose facets follow every tissue interface (gmsh OpenCASCADE
fragments of concentric spheres), piecewise-constant conductivity per tissue, and the electrode current density as
a Neumann flux on the scalp (uniform over each cap, defined by its angle to the electrode axis). The constant null
space of the pure Neumann problem is removed in the Krylov solver (CG + BoomerAMG).
"""
import numpy as np
import ufl
from dolfinx import default_scalar_type, fem, geometry
from dolfinx.fem.petsc import assemble_matrix, assemble_vector
from mpi4py import MPI
from petsc4py import PETSc


def build_mesh(radii, h_shell, h_core, comm=MPI.COMM_WORLD):
    import gmsh
    from dolfinx.io import gmsh as gmshio
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("head")
    if comm.rank == 0:
        balls = [gmsh.model.occ.addSphere(0, 0, 0, r) for r in radii]
        out, _ = gmsh.model.occ.fragment([(3, balls[-1])], [(3, b) for b in balls[:-1]])
        gmsh.model.occ.synchronize()
        vols = gmsh.model.getEntities(3)
        # tag each volume by the shell it belongs to, from the radius of its bounding box
        shells = {}
        for dim, tag in vols:
            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
            r_out = 0.5 * (xmax - xmin)
            k = int(np.argmin([abs(r_out - r) for r in radii]))
            shells.setdefault(k, []).append(tag)
        for k, tags in shells.items():
            gmsh.model.addPhysicalGroup(3, tags, k + 1)
        outer = [t for d, t in gmsh.model.getBoundary([(3, t) for t in shells[len(radii) - 1]], oriented=False)
                 if abs(gmsh.model.getBoundingBox(2, t)[3] - radii[-1]) < 1e-4]
        gmsh.model.addPhysicalGroup(2, outer, 100)
        # mesh size: fine near the shells, coarser in the core
        f = gmsh.model.mesh.field
        f.add("MathEval", 1)
        r_in = radii[0]
        f.setString(1, "F", f"{h_core} + ({h_shell} - {h_core}) * Max(0, Min(1, (Sqrt(x^2+y^2+z^2) - {0.5 * r_in}) / {0.4 * r_in}))")
        f.setAsBackgroundMesh(1)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.model.mesh.generate(3)
    md = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=3)
    gmsh.finalize()
    return md.mesh, md.cell_tags, md.facet_tags


class Head:
    def __init__(self, mesh, cell_tags, facet_tags, sigma, R, alpha, degree=2):
        self.mesh, self.R, self.alpha = mesh, R, alpha
        self.V = fem.functionspace(mesh, ("Lagrange", degree))
        Q = fem.functionspace(mesh, ("DG", 0))
        self.sigma = fem.Function(Q)
        for k, s in enumerate(sigma):
            cells = cell_tags.find(k + 1)
            self.sigma.x.array[cells] = s
        self.ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags, subdomain_id=100)
        u, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        a = fem.form(self.sigma * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)
        self.A = assemble_matrix(a)
        self.A.assemble()
        ns = PETSc.NullSpace().create(constant=True, comm=mesh.comm)
        self.A.setNullSpace(ns)
        self.ns = ns
        self.ksp = PETSc.KSP().create(mesh.comm)
        self.ksp.setOperators(self.A)
        self.ksp.setType("cg")
        self.ksp.getPC().setType("hypre")
        self.ksp.setTolerances(rtol=1e-11, max_it=2000)
        self.v = v
        self.x = ufl.SpatialCoordinate(mesh)
        W = fem.functionspace(mesh, ("DG", degree - 1, (3,)))
        self.W = W

    def _caps(self, e_plus, e_minus, I):
        """Injected (at e_plus) and extracted (at e_minus) current densities on the scalp, as UFL expressions."""
        J0 = I / (2 * np.pi * self.R ** 2 * (1 - np.cos(self.alpha)))
        rhat = self.x / ufl.sqrt(ufl.dot(self.x, self.x))
        c = np.cos(self.alpha)
        ep = ufl.as_vector([float(t) for t in e_plus])
        em = ufl.as_vector([float(t) for t in e_minus])
        return (J0 * ufl.conditional(ufl.ge(ufl.dot(rhat, ep), c), 1.0, 0.0),
                J0 * ufl.conditional(ufl.ge(ufl.dot(rhat, em), c), 1.0, 0.0))

    def electrode_currents(self, e_plus, e_minus, I=1.0):
        """Current entering at e_plus and leaving at e_minus, integrated over the meshed scalp facets (the Neumann
        data the solver sees), and the net current (would be removed with the null space before the solve)."""
        g_in, g_out = self._caps(e_plus, e_minus, I)
        comm = self.mesh.comm
        tot = lambda f: comm.allreduce(fem.assemble_scalar(fem.form(f * self.ds)), op=MPI.SUM)  # noqa: E731
        inj, ext = tot(g_in), tot(g_out)
        return dict(injected=float(inj), extracted=float(ext), net_over_I=float((inj - ext) / I),
                    injected_over_I=float(inj / I), extracted_over_I=float(ext / I))

    def solve_pair(self, e_plus, e_minus, I=1.0):
        """Potential and E = -grad(phi) (as a DG field) for current I in at e_plus and out at e_minus."""
        g_in, g_out = self._caps(e_plus, e_minus, I)
        g = g_in - g_out
        b = assemble_vector(fem.form(g * self.v * self.ds))
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        self.ns.remove(b)
        phi = fem.Function(self.V)
        self.ksp.solve(b, phi.x.petsc_vec)
        phi.x.scatter_forward()
        self.iterations = self.ksp.getIterationNumber()
        E = fem.Function(self.W)
        E.interpolate(fem.Expression(-ufl.grad(phi), self.W.element.interpolation_points))
        return phi, E

    def probe(self, f, pts):
        """Values of f at points (serial helper: every point must be owned by this process)."""
        tree = geometry.bb_tree(self.mesh, self.mesh.topology.dim)
        cand = geometry.compute_collisions_points(tree, pts)
        coll = geometry.compute_colliding_cells(self.mesh, cand, pts)
        cells = np.array([coll.links(i)[0] if len(coll.links(i)) else -1 for i in range(len(pts))])
        ok = cells >= 0
        out = np.full((len(pts), f.function_space.value_size if hasattr(f.function_space, "value_size") else 1), np.nan)
        vals = f.eval(pts[ok], cells[ok])
        out[ok] = vals.reshape(ok.sum(), -1)
        return out
