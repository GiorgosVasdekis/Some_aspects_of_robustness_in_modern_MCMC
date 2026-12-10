% MATLAB script: generate and save two plots of f(x)
% Author: ChatGPT (GPT-5)
% Date: 2025-10-15

% Number of points
n = 25;

% Generate uniform random points in [-10, 10]^2
rng(42); % for reproducibility
points = -10 + 20 * rand(n, 2);

% Define h(r) = sign(r) * log(1 + |r|)
h = @(r) sign(r) .* log(1 + abs(r));

% Compute f(x) = h(|x|) * x / ||x||
norms = sqrt(sum(points.^2, 2));
hx = h(norms);
transformed_points = (hx ./ norms) .* points;

%% Plot 1: Original points
figure;
scatter(points(:,1), points(:,2), 70, 'b', 'filled');
xlim([-10 10]);
ylim([-10 10]);
axis equal;
grid on;
xlabel('x_1');
ylabel('x_2');

% Save Plot 1
saveas(gcf, 'plot1_original.png');

%% Plot 2: Transformed points
figure;
scatter(transformed_points(:,1), transformed_points(:,2), 70, 'r', 'filled');
xlim([-10 10]);
ylim([-10 10]);
axis equal;
grid on;
xlabel('x_1');
ylabel('x_2');

% Save Plot 2
saveas(gcf, 'plot2_transformed.png');

disp('✅ Saved plots as: plot1_original.png and plot2_transformed.png');

