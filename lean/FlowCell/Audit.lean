import FlowCell

/-!
# Axiom audit

Every top-level theorem of the development is listed here. Running
`lake env lean FlowCell/Audit.lean` prints the axioms each depends on; the only
acceptable ones are `propext`, `Classical.choice`, and `Quot.sound`.
-/

#print axioms flowcell_smoke
