# HighwayEnv SQE Testing
A Test Based Analysis of Autonomous Driving and Decision-Making
Simulations based on the <a href="https://highway-env.farama.org/" target="_blank">HighwayEnv</a> project

Autonomous and driver-assisted vehicles must make real-time decisions in highly dynamic environments. As such, these must be tested and trained via simulators to develop and achieve reliable behavior for the vehicle under test. The open-source project HighwayEnv (https://github.com/Farama-Foundation/HighwayEnv) is a Python library that provides an environment that supports simulation of an autonomous vehicle along with a configurable number of other vehicles, via potential environments depicting typical driving scenarios.

This project applies two formal testing techniques to the HighwayEnv library, specifically to the Highway and Merge environments. Test techniques utilized are Partition Testing and Finite State Machine analysis and testing. An initial boundary analysis was also performed. 


***

# HighwayEnv Project Information

<p align="center">
    <a href="https://highway-env.farama.org/" target="_blank">
        <img src="https://highway-env.farama.org/main/_static/img/highway-text.png" width="500px" />
    </a>
</p>

<p align="center">
    <img src="https://highway-env.farama.org/main/_static/animations/highway-env.gif"><br/>
    <em>An episode of one of the environments available in HighwayEnv.</em>
</p>

A collection of environments for autonomous driving and tactical decision-making tasks. Originally developed by [Edouard Leurent](https://github.com/eleurent) and currently maintained by [Jin Huang](https://github.com/Trenza1ore).

