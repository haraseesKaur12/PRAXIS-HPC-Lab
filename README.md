
# PRAXIS-HPC-Lab

## PRAXIS: A Communication-Oriented Framework for Low-Cost Experimental HPC Education

PRAXIS is an experimental learning framework designed to bridge the gap between MPI programming and system-level performance analysis in High-Performance Computing (HPC) education.

The framework was implemented through the Distributed and High Performance Computing Laboratory course (CS565) at the Indian Institute of Technology Ropar (IIT Ropar), India.

PRAXIS integrates real MPI execution, communication measurement, collective-algorithm analysis, performance modelling, trace-based simulation, and simulation–execution gap analysis.

## LITE-Pi: Experimental HPC Testbed

LITE-Pi (Low-cost Pi-based Instructional Testbed for Experimentation) is a Raspberry Pi 5-based HPC cluster developed to support accessible, multi-user experimental HPC education.

### Cluster Configuration

| Component | Specification |
|---|---|
| Cluster organisation | 1 master and 10 compute nodes |
| Compute platform | Raspberry Pi 5 |
| Processor | Quad-core Arm Cortex-A76 |
| Memory | 16 GB RAM per node |
| Storage | 256 GB SSD per node |
| Interconnect | Gigabit Ethernet |
| Operating system | Raspberry Pi OS (64-bit) |
| Resource management | SLURM |
| Shared storage | GlusterFS |
| MPI implementations | Open MPI and MPICH |
| System monitoring | Prometheus and Grafana |
| Approximate hardware cost | INR 2,53,000 (April 2025) |

## Course Structure

The laboratory course follows five progressive modules:

1. **Introduction to HPC and Parallel Programming**
   - HPC fundamentals and cluster architecture
   - Raspberry Pi cluster setup
   - Point-to-point communication and MPI programming

2. **Collective Communication Algorithms**
   - MPI collective algorithms
   - Communication models and virtual topologies
   - Comparative performance analysis

3. **Profiling and Benchmarking**
   - Netgauge and OSU Micro-Benchmarks
   - Performance measurement
   - System behaviour analysis

4. **Analysis, Simulation and Optimisation**
   - Trace-based analysis
   - SimGrid and LogGOPSim
   - Communication optimisation
   - Scaling from testbeds to production HPC clusters

5. **Advanced HPC Topics**
   - Multicast-based collective communication
   - MPI message matching
   - Distributed data parallelism
   - Emerging HPC and machine learning training pipelines

## Repository Contents

| Resource | Description |
|---|---|
| [Course Slides](./Course_Slides/) | Teaching materials covering the HPC laboratory modules. |
| [Pre- and Post-Tests](./Pre_Post_Tests/) | Assessment materials based on Bloom's taxonomy. |
| [Projects](./Projects/) | Instructions for simulation-based performance modelling and simulation–execution gap analysis. |
| [Student Project Reports](./Student_Project_Reports/) | Student investigations into communication performance, modelling limitations, and simulation prediction errors. |
| [CS565 Course Template](./CS565_HPC_Lab_Course_Template.pdf) | Laboratory course template for curriculum planning and adoption. |
| LITE-Pi Cluster Setup Guide | Cluster installation, configuration, deployment challenges, and implementation guidance. |

## Experimental Learning Workflow

MPI Programming → Communication Measurement → Collective-Algorithm Analysis → Performance Modelling → Simulation → Simulation–Execution Comparison → Model Refinement

Students undertake cross-platform experiments using LITE-Pi and a production HPC cluster at C-DAC to investigate the influence of system architecture, network characteristics, message size, and process count on communication performance.

## Student Assessment

Learning outcomes are evaluated through:

- Bloom's taxonomy-based pre- and post-tests
- Graded and ungraded laboratory assignments
- Simulation-based projects
- Laboratory testing
- Final grades
- Student feedback

The framework also incorporates STREAM, HPL, and OSU benchmarking, along with system telemetry, to characterise the performance and operational reliability of the experimental testbed.

## Reproducibility and Adoption

This repository provides educational resources to support instructors, students, and researchers interested in developing low-cost experimental HPC laboratories.

The materials are organised to facilitate curriculum adoption, cluster deployment, communication-performance experimentation, and simulation-based learning.

## Associated Research

**PRAXIS: A Communication-Oriented Framework for Low-Cost Experimental HPC Education**

Authors: Harasees Kaur, Sankalp Shashi, Umesh Konduru, Amit Kumar, Balwinder Sodhi, and Jagpreet Singh.

## Acknowledgments

The authors acknowledge the support of IIT Ropar, IIT Bhilai, the CIM Club and Varun Choudhary for mechanical design and fabrication support, and C-DAC for providing access to production HPC infrastructure for cross-platform experimentation.
