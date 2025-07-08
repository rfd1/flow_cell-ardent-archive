Flow Cell
=========

TODO
====

Paper
-----

o [ ] Continue as before with finishing writing up of paper. No need to go over previous part now.


    - [x] Do we need to assume that the gradient of water composition in the gas is small?

    - [ ] Rewrite paper neglecting gradient in water composition

    - [ ] Try new variational formulation with real function space to solve everything at once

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
