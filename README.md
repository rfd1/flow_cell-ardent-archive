Flow Cell
=========

TODO
====

Leave
-----
o [ ] Change amount of regularization on lambda_g as get closer to solution.


Paper
-----
o [ ] Finish convergence analyses. Compare to nodal errors and also error at point(?) at boundary
o [ ] Finish writing simulation paper



Paper, future
-------------

- [ ] Make Gateaux derivative and compare to ufl.derivative

- [ ] Consider modifying this instead of changing lambdal and D

- [ ] Add epsilon times identity to the Gateaux derivative
<!-- 
- [ ] Why do we not get mass conservation anymore when we include
        the water velocity? -->

- [ ] Look into chens method for proof o nonlinear pde with mixed
      expanded method and see how if we can adapt
- [ ] Show to Tony/Ryan


Experiments
-----------
o [x] See reMarkable notebook. Leak or change in spacer properties?

o [ ] [See Results](compare_to_flow_cell/data/water-transverse-aging.png)

    - [ ] Verify that we had a typo at high water pressure (109.2 instead of 190.2)

    - [ ] Perform measurements at low and high pressure to make sure that the change in friction factor is small in this regime

    - [ ] Setup measurements for pressure drop with channels perpendicular to flow direction
