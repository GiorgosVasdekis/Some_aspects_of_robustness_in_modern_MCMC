function g = grad_only(logpost, x)
% Returns only the gradient from [logp, grad] = logpost(x).
    [~, g] = logpost(x);
end
