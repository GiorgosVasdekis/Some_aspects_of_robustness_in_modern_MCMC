%% Stereographic projection from R to S^1 (unit circle, south pole at origin)
clear; clc; close all;

% Circle: radius 1, centered at (0,1)
theta = linspace(0, 2*pi, 400);
circle_x = cos(theta);
circle_y = sin(theta) + 1; % shift y by 1

% Create larger figure
figure('Position',[100, 100, 1200, 600]); hold on; axis equal; grid on;

% Emphasized x-axis (R)
hx = plot([-6 6],[0 0],'k-','LineWidth',2);

% Circle (S^1)
hc = plot(circle_x, circle_y, 'k-', 'LineWidth', 1.5);

% North pole
north = [0, 2];
hn = plot(north(1), north(2), 'ro', 'MarkerFaceColor','r', 'MarkerSize',8);

% Sample points on R (exclude 0)
sample_x = [-4, 3]; 
hb = plot(sample_x, zeros(size(sample_x)), 'bo', 'MarkerFaceColor','b', 'MarkerSize',8);

% Dashed lines from north pole to blue points and magenta intersections
for i = 1:length(sample_x)
    x0 = sample_x(i);
    y0 = 0;
    % Dashed line
    plot([north(1), x0], [north(2), y0], 'r--','LineWidth',1.2);
    
    % Compute intersection with circle
    a = (0 - x0)^2 + (2 - 0)^2;
    b = 2*(x0*(0 - x0) + (0-1)*(2-0));
    c = x0^2 + (0-1)^2 -1;
    t_sol = (-b - sqrt(b^2 -4*a*c))/(2*a); 
    ix = x0 + t_sol*(0 - x0);
    iy = 0 + t_sol*(2 - 0);
    plot(ix, iy, 'mo', 'MarkerFaceColor','m','MarkerSize',8);
end

xlabel('x'); ylabel('y');

% Legend
legend([hb, plot(nan,nan,'mo','MarkerFaceColor','m'), hn, hx, hc], ...
       {'Points in \bfR', 'Mapped points in \bfS^1', 'North pole', 'Real line \bfR', 'Circle \bfS^1'}, ...
       'Location','northeastoutside');

xlim([-6 6]); ylim([-0.5 2.5]);
grid on;




