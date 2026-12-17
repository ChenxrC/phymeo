"""Resolve a small stalled friction patch, with no change to its Coulomb law."""

import numpy as np


def friction_patch(rows, inverse, weights, velocity, particles, budget):
    """Return a candidate impulse correction. The caller checks the original constraints."""
    nodes = np.unique(np.concatenate([r[2] for r in rows]))
    shape = np.zeros((len(rows), len(nodes)))
    for i, row in enumerate(rows):
        shape[i, np.searchsorted(nodes, row[2])] = row[3]
    jac = np.vstack([r[5] for r in rows])
    # Include shared flexible vertices and all rigid axes, even across fingers.
    gram = jac @ inverse @ jac.T + np.kron((shape * weights[nodes]) @ shape.T, np.eye(3))
    old = np.concatenate([r[9] for r in rows])
    free = jac @ velocity - (shape @ particles[nodes]).ravel() - gram @ old
    normals = np.stack([r[4] for r in rows])
    target = np.array([r[7] for r in rows])
    mu = np.array([r[8] for r in rows])
    v0 = free.reshape(-1, 3) - target[:, None]*normals
    mobility = np.trace(gram)/len(old)
    if not np.isfinite(mobility) or mobility <= 0.:
        return None

    def residual(x, eps, scale):
        # Project normal impulse onto the half-line, then tangential impulse
        # onto the disk of radius mu * normal. eps only smooths intermediate
        # max() operations. Positive scale does not affect exact fixed points.
        force = x.reshape(-1, len(rows), 3)
        v = (x @ gram.T).reshape(force.shape) + v0
        trial = force - v / scale
        fn = np.sum(trial*normals, axis=-1)
        tangent = trial - normals*fn[:, :, None]
        fn = .5*(fn + np.hypot(fn, eps))
        limit = fn*mu
        length = np.linalg.norm(tangent, axis=-1)
        denom = .5*(limit + length + np.hypot(length-limit, eps))
        new = fn[:, :, None]*normals + (limit/np.maximum(denom, 1.e-30))[:, :, None]*tangent
        return (force-new).reshape(-1, len(old))

    # Near-coincident contacts have much lower relative mobility than a
    # single row. Try smaller projection scales first and cap total work.
    eye = np.eye(len(old))
    perturbations = np.vstack((eye, -eye))
    steps = 2.**(-np.arange(12)[:, None])
    for factor in (1.e-4, 1.e-5, 3.e-4, 1.e-3, 3.e-5, 1.e-2):
        scale = factor*np.trace(gram)/len(old)
        initial = np.linalg.norm(residual(old, 0., scale))
        for fraction in (.03, .3, .003, 3., .0003, .1, 1.):
            x = old.copy()
            eps = initial*fraction
            while budget > 0:
                budget -= 1
                if np.linalg.norm(residual(x, 0., scale)) < 1.e-11:
                    return (x-old).reshape(-1, 3)
                h = max(1.e-13, np.linalg.norm(x)*1.e-8)
                error = residual(x, eps, scale)[0]
                # Evaluate the paired differences in one batch, with the
                # same perturbation and central-difference stencil.
                sides = residual(x+h*perturbations, eps, scale)
                derivative = (sides[:len(old)]-sides[len(old):]).T/(2*h)
                if not np.isfinite(derivative).all():
                    return None
                try:
                    delta = np.linalg.lstsq(derivative, error, rcond=1.e-11)[0]
                except np.linalg.LinAlgError:
                    return None
                trials = x - steps*delta
                costs = np.linalg.norm(residual(trials, eps, scale), axis=1)
                best = np.argmin(costs)
                if costs[best] >= np.linalg.norm(error):
                    break
                x = trials[best]
                if costs[best] < eps*.03:
                    eps *= .25
            if not budget:
                return None
    return None
