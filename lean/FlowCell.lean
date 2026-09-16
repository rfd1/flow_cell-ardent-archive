-- Root module of the FlowCell development: machine-checked proofs for the TIPM manuscript.
-- See README.md for the traceability table from paper labels to declarations.
import FlowCell.Closures.Assumptions
import FlowCell.Closures.Derived
import FlowCell.Kirchhoff.Transform
import FlowCell.Kirchhoff.Closure
import FlowCell.Mesh.Graded
import FlowCell.Newton.Perturbation
import FlowCell.SaddlePoint.Abstract
import FlowCell.SaddlePoint.MixedSpaces
import FlowCell.SaddlePoint.InfSup
import FlowCell.SaddlePoint.Continuity
import FlowCell.SaddlePoint.KernelStability
import FlowCell.SaddlePoint.FrozenTheorem
import FlowCell.Symmetry.Dyadic
import FlowCell.Symmetry.ReflectionPrinciple
import FlowCell.Symmetry.Problem2D
import FlowCell.VGM.Raw
import FlowCell.VGM.Monotonicity
import FlowCell.VGM.WetEnd
import FlowCell.VGM.Capped
import FlowCell.VGM.Exponents
import FlowCell.VGM.Closure
