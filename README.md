Flow Cell
=========

TODO
====

Paper
-----

o [ ] Continue as before with finishing writing up of paper. No need to go over previous part now.

    - [x] Write down Gateaux derivative and compare hard-coded form to ufl.derivative

    - [x] Write down outlet flows in dimensionless form with relation to variational form

    - [x] Code up 1D as before

    - [x] Write down mesh results in more detail

    - [ ] Write down results from calculation and convergence analysis, mass balance
        
            - [ ] Finish describing standard approach and noting that no improvement with increasing k likely due to lack of regularity.
            - [ ] Look at nodal norm vs number of refiments--compare to coarsest mesh coords only
            - [ ] Look at convergence of velocity instead of energy norm
            - [ ] Compare to higher order

    - [ ] Write up post-processing part

    - [ ] Repeat above for post-processing methods

Paper, future
-------------

- [ ] Make Gateaux derivative and compare to ufl.derivative

- [ ] Consider modifying this instead of changing lambdal and D

- [ ] Add epsilon times identity to the Gateaux derivative


Experiments
-----------
o [x] See reMarkable notebook. Leak or change in spacer properties?

o [ ] [See Results](compare_to_flow_cell/data/water-transverse-aging.png)

    - [ ] Verify that we had a typo at high water pressure (109.2 instead of 190.2)

    - [ ] Perform measurements at low and high pressure to make sure that the change in friction factor is small in this regime

    - [ ] Setup measurements for pressure drop with channels perpendicular to flow direction
