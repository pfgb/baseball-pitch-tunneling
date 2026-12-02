# What is this?

This is a small, learning project to apply data science to baseball pitching data.

The main objective is to learn on a hands-on project about something that I enjoy so that I can apply my theoretical knowledge with practical problems.

Learning industry practices with TDD (test Driven Development) and Git is also a secondary objective.

This is basically a placeholder README.md while the project is still being implemented.


## Guide:

At src/tunneling/kinematics.py there is an implementation that calculates the ratio of separation between pitches at home plate vs the separation at decision plane. This is a metric that indicates pítch tunneling: how different pitches look the same for the batter at the earlier part of the trajectory and how the later trajectory changes based on pitch type. The bigger the ratio of the difference the better for the pitcher. Imagine if a fastball and a curveball look the same at the beginning: the batter basically has to guess what is the pitch type and make a decision on whether to attempt to hit it without having full knowledge of it. Of course, this the trajectory isn't the only thing batters look for to decide the type of pitch, but it is an important aspect.

This ratio is a very simple calculation: first the average position of the pitch at decision point and at home plate is calculated for every pitcher and pitch type. Then, they are paired for primary and secondary pitches for every pitcher and the Euclidean distance between the average point is calculated at both points. Finally the ratio is simply the separation at home plate divided by the distance at decision plane.

At notebooks/01_kinematics_postseason.ipynb an example of the results can be seen with data coming from the 2026 MLB Postseason, which can be easily found at Statcast. Some auxiliar plots also help to understand the results: comparisons between the pitchers (top-left is better), stability of the ratio regarding the count of the secondary pitch, boxplots to identify outliers in pitch combinations and finally a direct comparison between Cam Schlittler four-seam fastball and curveball at decision plane and at home plate with the strike zone as a reference.




