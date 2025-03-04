Flow Cell
=========

- What happens if we set the residual saturation to be different than 1? Does this solve the blow-up issue? No

TODO
====

o [x] Add description of cut-off to latex

    o [x] implement method for calculating in van_g*.py

    o [x] Update tests if needed

    o [x] Visualize again

    o [x] Add description and plots to latex

o [x] Update calculations in presentation with new model and in latex, no post-processing yet

o [x] Visualize solution

<!-- o [ ] Go through notes again and see whether it would make sense to scale pressure by the inlet water pressure. I don't want to do this because then we have dramatically different scalings for OP Gen2 and the flow cell. It would be confusing -->

o [x] Update quartic extrapolation for lambda l in latex

o [x] Investigate global conservation of mass

o [x] Update post-processing calculations in presentation with new model and in latex

o [x] Investigate global conservation of mass with mixed.
      Does inlet flow rate not being zero account for error?

o [x] Visualize solution with velocities

o [x] Do convergence analysis using nodal-point norms

o [x] Use more nodes closer to inlet water boundary

    o [x] How does global conservation of mass with mixed change? Is it better? It is smaller

    o [x] How does velocity change at the bottom, is it closer to zero? It is smaller and the 

o [ ] Finish presentation and send to T/R

o [ ] Update post-processing calculation in latex

o [ ] Add description of post-processing to latex
