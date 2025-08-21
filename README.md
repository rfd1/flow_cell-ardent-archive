Flow Cell
=========

TODO
====

Leave
-----
o [ ] Code up splitting technique. Does it solve? Does it solve at many different conditions? If so...

        o [ ] Change lambdaL and lambdaG and Pc to satisfy theta condition

Paper
-----
o [ ] Finish convergence analyses. Compare to nodal errors and also error at point(?) at boundary

Paper, future
-------------

- [ ] Make Gateaux derivative and compare to ufl.derivative

- [ ] Consider modifying this instead of changing lambdal and D

- [ ] Add epsilon times identity to the Gateaux derivative

- [ ] Why do we not get mass conservation anymore when we include
        the water velocity?


Experiments
-----------
o [x] See reMarkable notebook. Leak or change in spacer properties?

o [ ] [See Results](compare_to_flow_cell/data/water-transverse-aging.png)

    - [ ] Verify that we had a typo at high water pressure (109.2 instead of 190.2)

    - [ ] Perform measurements at low and high pressure to make sure that the change in friction factor is small in this regime

    - [ ] Setup measurements for pressure drop with channels perpendicular to flow direction
