% Clean plot of trace plots and rotated KDE for x1

% Step sizes and settings
hs = [0.1, 0.01, 0.001, 0.0001];
colors = {'m', 'b', 'g', 'r'};
labels = {'h = 0.1', 'h = 0.01', 'h = 0.001', 'h = 0.0001'};
B = 10;
K_trace = 1000;
d=1;

% Prepare figure
figure;
hold on;
trace_handles = gobjects(1, 4);  % store handles for legend

% Run and plot traces
for i = 1:length(hs)
    h = hs(i);
    samples = TruncatedMALA(h, B, K_trace, d, 100 + i);
    x1_trace = samples(:, 1);
    
    h_trace = plot(0:K_trace, x1_trace, ...
        'Color', colors{i}, ...
        'DisplayName', labels{i}, ...
        'LineWidth', 1);
    
    trace_handles(i) = h_trace;
end

xlabel('Iteration');
ylabel('x_1');
%title('Trace plots of x_1 for different step sizes');

box on;



% Store axis limits for density placement
ax = gca;
ylims = ax.YLim;
xlims = ax.XLim;
x_shift = xlims(2) + 50;


% Add target density (rotated and shifted right)
target_pdf = @(x) (1/1.8128) * exp(-x.^4);
x_vals = linspace(-4, 4, 400);
pdf_vals = target_pdf(x_vals);

% Scale to match vertical space, shift horizontally
scale_factor = K_trace * 0.8;
x_shift = K_trace + 100;
scaled_pdf = pdf_vals * scale_factor;

plot(scaled_pdf + x_shift, x_vals, 'k', 'LineWidth', 2, 'DisplayName', 'Target \pi(x)');





% Adjust limits to avoid cutting off the density
xlim([0, x_shift + max(scaled_pdf) + 50]);
ylim([-5, 5]);


% Add legend to show step sizes and target
legend('Location', 'southwest');



