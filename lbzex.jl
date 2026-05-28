using Plots
using ProgressMeter
using LinearAlgebra

# --- Configuration & Constants ---
const N_ITERATIONS = 30_000
const REYNOLDS_NUMBER = 80

const N_POINTS_X = 300
const N_POINTS_Y = 50

const CYLINDER_CENTER_INDEX_X = div(N_POINTS_X, 5)
const CYLINDER_CENTER_INDEX_Y = div(N_POINTS_Y, 2)
const CYLINDER_RADIUS_INDICES = div(N_POINTS_Y, 9)

const MAX_HORIZONTAL_INFLOW_VELOCITY = 0.04

const VISUALIZE = true
const PLOT_EVERY_N_STEPS = 100
const SKIP_FIRST_N_ITERATIONS = 500

# --- LBM Grid: D2Q9 Velocity Setup ---
#=
6   2   5
  \ | /
3 - 0 - 1
  / | \
7   4   8 
=#
# Julia uses 1-based indexing, so velocities 0-8 become 1-9
#=
7   3   6
  \ | /
4 - 1 - 2
  / | \
8   5   9 
=#
const LATTICE_VELOCITIES = [
     0  1  0 -1  0  1 -1 -1  1 ;  # x-directions
     0  0  1  0 -1  1  1 -1 -1    # y-directions
]

const OPPOSITE_LATTICE_INDICES = [1, 4, 5, 2, 3, 8, 9, 6, 7]

const LATTICE_WEIGHTS = [
    4/9,                          # Center Velocity [1]
    1/9,  1/9,  1/9,  1/9,        # Axis-Aligned Velocities [2, 3, 4, 5]
    1/36, 1/36, 1/36, 1/36        # 45° Velocities [6, 7, 8, 9]
]

const RIGHT_VELOCITIES = [2, 6, 9]
const UP_VELOCITIES    = [3, 6, 7]
const LEFT_VELOCITIES  = [4, 7, 8]
const DOWN_VELOCITIES  = [5, 8, 9]
const PURE_VERTICAL_VELOCITIES   = [1, 3, 5]
const PURE_HORIZONTAL_VELOCITIES = [1, 2, 4]

# --- Helper Functions ---

"""
Computes macroscopic density and velocity profile in place.
"""
function compute_macro_quantities!(f, density, u)
    density .= 0.0
    u .= 0.0
    
    for q in 1:9
        cx = LATTICE_VELOCITIES[1, q]
        cy = LATTICE_VELOCITIES[2, q]
        for j in 1:N_POINTS_Y
            for i in 1:N_POINTS_X
                fq = f[i, j, q]
                density[i, j] += fq
                u[i, j, 1]     += fq * cx
                u[i, j, 2]     += fq * cy
            end
        end
    end
    
    for j in 1:N_POINTS_Y
        for i in 1:N_POINTS_X
            rho = density[i, j]
            u[i, j, 1] /= rho
            u[i, j, 2] /= rho
        end
    end
end

"""
Computes equilibrium discrete velocities in place.
"""
function get_equilibrium!(feq, density, u)
    for q in 1:9
        cx = LATTICE_VELOCITIES[1, q]
        cy = LATTICE_VELOCITIES[2, q]
        w  = LATTICE_WEIGHTS[q]
        for j in 1:N_POINTS_Y
            for i in 1:N_POINTS_X
                rho  = density[i, j]
                ux   = u[i, j, 1]
                uy   = u[i, j, 2]
                
                projected = cx * ux + cy * uy
                mag_sq    = ux^2 + uy^2
                
                feq[i, j, q] = rho * w * (1.0 + 3.0 * projected + 4.5 * projected^2 - 1.5 * mag_sq)
            end
        end
    end
end

"""
Computes the vorticity (curl) using a central-difference approach.
"""
function compute_curl!(curl, u)
    for j in 1:N_POINTS_Y
        for i in 1:N_POINTS_X
            # d_u / d_y (y-derivative of horizontal velocity)
            dudy = (j == 1) ? (u[i, 2, 1] - u[i, 1, 1]) :
                   (j == N_POINTS_Y) ? (u[i, N_POINTS_Y, 1] - u[i, N_POINTS_Y-1, 1]) :
                   0.5 * (u[i, j+1, 1] - u[i, j-1, 1])

            # d_v / d_x (x-derivative of vertical velocity)
            dvdx = (i == 1) ? (u[2, j, 2] - u[1, j, 2]) :
                   (i == N_POINTS_X) ? (u[N_POINTS_X, j, 2] - u[N_POINTS_X-1, j, 2]) :
                   0.5 * (u[i+1, j, 2] - u[i-1, j, 2])

            curl[i, j] = dvdx - dudy
        end
    end
end

# --- Main Simulation Loop ---

function main()
    # Physics parameters
    kinematic_viscosity = (MAX_HORIZONTAL_INFLOW_VELOCITY * CYLINDER_RADIUS_INDICES) / REYNOLDS_NUMBER
    relaxation_omega    = 1.0 / (3.0 * kinematic_viscosity + 0.5)

    # Obstacle Mask
    obstacle_mask = zeros(Bool, N_POINTS_X, N_POINTS_Y)
    for j in 1:N_POINTS_Y
        for i in 1:N_POINTS_X
            if sqrt((i - CYLINDER_CENTER_INDEX_X)^2 + (j - CYLINDER_CENTER_INDEX_Y)^2) < CYLINDER_RADIUS_INDICES
                obstacle_mask[i, j] = true
            end
        end
    end

    # Pre-allocate variables
    f        = zeros(Float64, N_POINTS_X, N_POINTS_Y, 9)
    f_post   = zeros(Float64, N_POINTS_X, N_POINTS_Y, 9)
    feq      = zeros(Float64, N_POINTS_X, N_POINTS_Y, 9)
    density  = ones(Float64, N_POINTS_X, N_POINTS_Y)
    u        = zeros(Float64, N_POINTS_X, N_POINTS_Y, 2)
    curl     = zeros(Float64, N_POINTS_X, N_POINTS_Y)
    vel_mag  = zeros(Float64, N_POINTS_X, N_POINTS_Y)

    # Initialize profile
    velocity_profile = zeros(Float64, N_POINTS_X, N_POINTS_Y, 2)
    velocity_profile[:, :, 1] .= MAX_HORIZONTAL_INFLOW_VELOCITY

    # Initialize f to equilibrium state
    get_equilibrium!(f, density, velocity_profile)

    # Plot helper geometry (cylinder outline)
    θ = range(0, 2π, length=100)
    circle_x = CYLINDER_CENTER_INDEX_X .+ CYLINDER_RADIUS_INDICES .* cos.(θ)
    circle_y = CYLINDER_CENTER_INDEX_Y .+ CYLINDER_RADIUS_INDICES .* sin.(θ)

    # Initialize Real-time plot window if visualizing
    if VISUALIZE
        gr() # Use GR backend for real-time plotting
    end

    # Create a blank animation container before the loop starts
    anim = Animation()

    println("Starting Lattice Boltzmann Simulation...")
    @showprogress for iteration in 1:N_ITERATIONS

        # (1) Outflow Boundary Condition (Right Wall)
        for q in LEFT_VELOCITIES
            for j in 1:N_POINTS_Y
                f[end, j, q] = f[end-1, j, q]
            end
        end

        # (2) Update Macroscopic Quantities
        compute_macro_quantities!(f, density, u)

        # (3) Inflow Dirichlet BC using Zou/He Scheme
        for j in 2:(N_POINTS_Y-1)
            u[1, j, 1] = velocity_profile[1, j, 1]
            u[1, j, 2] = velocity_profile[1, j, 2]
        end

        for j in 1:N_POINTS_Y
            sum_pure_vert = 0.0
            for q in PURE_VERTICAL_VELOCITIES
                sum_pure_vert += f[1, j, q]
            end
            
            sum_left = 0.0
            for q in LEFT_VELOCITIES
                sum_left += f[1, j, q]
            end
            
            density[1, j] = (sum_pure_vert + 2.0 * sum_left) / (1.0 - u[1, j, 1])
        end

        # (4) Compute Equilibria
        get_equilibrium!(feq, density, u)

        # Apply missing components from Zou/He at inflow
        for q in RIGHT_VELOCITIES
            for j in 1:N_POINTS_Y
                f[1, j, q] = feq[1, j, q]
            end
        end

        # (5) BGK Collision Step
        for q in 1:9
            for j in 1:N_POINTS_Y
                for i in 1:N_POINTS_X
                    f_post[i, j, q] = f[i, j, q] - relaxation_omega * (f[i, j, q] - feq[i, j, q])
                end
            end
        end

        # (6) Bounce-Back Boundary Conditions (Cylinder)
        for j in 1:N_POINTS_Y
            for i in 1:N_POINTS_X
                if obstacle_mask[i, j]
                    for q in 1:9
                        f_post[i, j, q] = f[i, j, OPPOSITE_LATTICE_INDICES[q]]
                    end
                end
            end
        end

        # (7) Streaming Step (Using Julia's highly optimized in-place circshift!)
        for q in 1:9
            dx = LATTICE_VELOCITIES[1, q]
            dy = LATTICE_VELOCITIES[2, q]
            circshift!(view(f, :, :, q), view(f_post, :, :, q), (dx, dy))
        end

        # (8) Visualization Setup
        if VISUALIZE && (iteration % PLOT_EVERY_N_STEPS == 0) && (iteration > SKIP_FIRST_N_ITERATIONS)
            compute_macro_quantities!(f, density, u)
            compute_curl!(curl, u)
            
            for j in 1:N_POINTS_Y
                for i in 1:N_POINTS_X
                    vel_mag[i, j] = sqrt(u[i, j, 1]^2 + u[i, j, 2]^2)
                end
            end

            # Heatmaps take matrix where rows match Y and columns match X
            p1 = heatmap(1:N_POINTS_X, 1:N_POINTS_Y, vel_mag', cmap=:ice, clims=(0.0, 0.06), title="Velocity Magnitude")
            plot!(p1, circle_x, circle_y, seriestype=:shape, color=:darkgreen, label="", aspect_ratio=:equal)

            p2 = heatmap(1:N_POINTS_X, 1:N_POINTS_Y, curl', cmap=:balance, clims=(-0.02, 0.02), title="Vorticity Magnitude")
            plot!(p2, circle_x, circle_y, seriestype=:shape, color=:darkgreen, label="", aspect_ratio=:equal)

            plt = plot(p1, p2, layout=(2, 1), size=(900, 500))
            display(plt)
            frame(anim, plt)
        end
    end
    # Save the final movie file at 24 frames per second
    println("Saving animation to fluid_simulation.mp4...")
    mp4(anim, "fluid_simulation.mp4", fps=24)
    println("Video saved successfully!")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
