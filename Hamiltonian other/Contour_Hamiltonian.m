%% Hamiltonian Dynamics for U(x) = x^4 (separate files)
clear; clc; close all;

%% Define x and v ranges
xrange = linspace(-2,2,200);
vrange = linspace(-3,3,200);
[xg, vg] = meshgrid(xrange, vrange);

%% Initial condition
y0 = [1; 0];  % x=1, v=0

%% Target potential
U = @(x) x.^4;
dU = @(x) 4*x.^3;

tspan = [0 10];  % ODE time span

%% ================= Figure 1: Quadratic kinetic energy K(v) = 0.5 v^2 =================
K_quad = @(v) 0.5*v.^2;
dK_quad = @(v) v;
H_quad = @(x,v) U(x) + K_quad(v);

f_quad = @(t,y) [dK_quad(y(2)); -dU(y(1))];

% Solve ODE
[t, Y] = ode45(f_quad, tspan, y0);

% Energy grid
Hg = H_quad(xg, vg);

% Create figure
figure('Position',[200 200 600 500]); hold on; box on;

% Plot all contours gray
contour(xg, vg, Hg, 20, 'LineColor', [0.6 0.6 0.6]);

% Bold contour for trajectory energy
H_traj = H_quad(y0(1), y0(2));
contour(xg, vg, Hg, [H_traj H_traj], 'LineColor', [0 0 0], 'LineWidth', 2);

% Overlay trajectory
plot(Y(:,1), Y(:,2), 'k-', 'LineWidth', 2);

% Mark initial condition
plot(y0(1), y0(2), 'ko', 'MarkerFaceColor', 'k', 'MarkerSize',6);
text(y0(1)+0.05, y0(2)+0.05, '(1,0)', 'FontSize',11);

xlabel('x'); ylabel('v');
axis tight; grid on;

% Save figure
saveas(gcf,'Hamiltonian_Quadratic.png');

%% ================= Figure 2: Non-quadratic kinetic energy K(v) = |v|^{4/3} =================
K_nonquad = @(v) abs(v).^(4/3);
dK_nonquad = @(v) (4/3)*sign(v).*abs(v).^(1/3);
H_nonquad = @(x,v) U(x) + K_nonquad(v);

f_nonquad = @(t,y) [dK_nonquad(y(2)); -dU(y(1))];

% Solve ODE
[t2, Y2] = ode45(f_nonquad, tspan, y0);

% Energy grid
Hg2 = H_nonquad(xg, vg);

% Create figure
figure('Position',[200 200 600 500]); hold on; box on;

% Plot all contours gray
contour(xg, vg, Hg2, 20, 'LineColor', [0.6 0.6 0.6]);

% Bold contour for trajectory energy
H_traj2 = H_nonquad(y0(1), y0(2));
contour(xg, vg, Hg2, [H_traj2 H_traj2], 'LineColor', [0 0 0], 'LineWidth', 2);

% Overlay trajectory
plot(Y2(:,1), Y2(:,2), 'k-', 'LineWidth', 2);

% Mark initial condition
plot(y0(1), y0(2), 'ko', 'MarkerFaceColor', 'k', 'MarkerSize',6);
text(y0(1)+0.05, y0(2)+0.05, '(1,0)', 'FontSize',11);

xlabel('x'); ylabel('v');
axis tight; grid on;

% Save figure
saveas(gcf,'Hamiltonian_NonQuadratic.png');

