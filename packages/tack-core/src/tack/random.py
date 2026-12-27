# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Random numbers in kernels, from a counter-based generator with explicit state.

Nothing here is hidden: a kernel seeds a ``u32`` state from the element it
works on and a stream number, and every draw returns the value and the next
state. The sequence is a pure function of those integers, so the same
program draws the same numbers on every backend and for any thread order,
and a NumPy reference that calls the ``np_`` mirrors below draws exactly
the same ones::

    from tack import random

    @tack.kernel
    def scatter(pos, n, frame):
        for i in range(n):
            state = random.seed(i, frame)        # element i of this frame
            u, state = random.uniform(state)     # f32 in [0, 1)
            z, state = random.normal(state)      # standard normal
            d, state = random.direction3(state)  # a unit 3-vector
            pos[i] = [u, z, d.x]

The generator is PCG's output permutation (RXS-M-XS on 32 bits) over a
linear congruential step, in wrapping ``u32`` arithmetic. ``uniform`` is
the state's top 24 bits scaled, so it is exact and identical everywhere;
``normal`` and the directions go through ``log``, ``sqrt``, ``cos`` and
``sin``, so they agree across backends to those functions' rounding.
Taichi's ``ti.random()`` keeps hidden per-thread state instead; its results
depend on the thread schedule and cannot be reproduced by a reference.
"""

import math

import numpy as np

import tack

MULTIPLIER = tack.constant(747796405, tack.u32)
INCREMENT = tack.constant(2891336453, tack.u32)
MIX = tack.constant(277803737, tack.u32)
S28 = tack.constant(28, tack.u32)
S22 = tack.constant(22, tack.u32)
S8 = tack.constant(8, tack.u32)
S4 = tack.constant(4, tack.u32)
TWO_PI = tack.constant(2 * math.pi)
SCALE = tack.constant(1.0 / 16777216.0)


@tack.func
def advance(state):
    """Advances a generator state by one step.

    Parameters
    ----------
    state : u32
        The current state.

    Returns
    -------
    u32
        The next state, which is also the 32 random bits ``state`` stands for.

    Examples
    --------
    The 32 random bits after each seed, scaled to ``[0, 1)``:

    ```python
    from tack import random

    @tack.kernel
    def example(out, frame):
        for i in range(len(out)):
            state = random.seed(i, frame)
            out[i] = tack.f32(random.advance(state) >> 8) / 16777216.0
    ```
    """
    x = tack.u32(state) * MULTIPLIER + INCREMENT
    word = ((x >> ((x >> S28) + S4)) ^ x) * MIX
    return (word >> S22) ^ word


@tack.func
def seed(index, stream):
    """Makes a state for one element of one stream.

    Parameters
    ----------
    index : int
        The element, typically the parallel loop's index.
    stream : int
        The stream: a frame, a pass, a purpose.

    Returns
    -------
    u32
        The state.

    Examples
    --------
    One number for each element, new ones for each ``frame``:

    ```python
    from tack import random

    @tack.kernel
    def example(out, frame):
        for i in range(len(out)):
            state = random.seed(i, frame)
            value, state = random.uniform(state)
            out[i] = value
    ```
    """
    return advance(tack.u32(index) ^ advance(tack.u32(stream)))


@tack.func
def uniform(state):
    """Draws an f32 uniformly distributed in ``[0, 1)``.

    Parameters
    ----------
    state : u32
        The current state.

    Returns
    -------
    value : f32
        The draw.
    state : u32
        The next state.

    Examples
    --------
    The mean of two draws, the second from the state the first returned:

    ```python
    from tack import random

    @tack.kernel
    def example(out, frame):
        for i in range(len(out)):
            state = random.seed(i, frame)
            a, state = random.uniform(state)
            b, state = random.uniform(state)
            out[i] = 0.5 * (a + b)
    ```
    """
    return tack.f32(state >> S8) * SCALE, advance(state)


@tack.func
def normal(state):
    """Draws from the standard normal distribution, by Box-Muller.

    Parameters
    ----------
    state : u32
        The current state.

    Returns
    -------
    value : f32
        The draw.
    state : u32
        The next state; the draw uses two states.

    Examples
    --------
    Numbers with mean 10 and standard deviation 2:

    ```python
    from tack import random

    @tack.kernel
    def example(out, frame):
        for i in range(len(out)):
            state = random.seed(i, frame)
            z, state = random.normal(state)
            out[i] = 10.0 + 2.0 * z
    ```
    """
    u1 = 1.0 - tack.f32(state >> S8) * SCALE              # in (0, 1], so log is finite
    state = advance(state)
    u2 = tack.f32(state >> S8) * SCALE
    return sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2), advance(state)


@tack.func
def direction2(state):
    """Draws a unit 2-vector of uniformly distributed direction.

    Parameters
    ----------
    state : u32
        The current state.

    Returns
    -------
    value : vec2
        The direction.
    state : u32
        The next state.

    Examples
    --------
    The length of each vector drawn, 1:

    ```python
    from tack import random

    @tack.kernel
    def example(out, frame):
        for i in range(len(out)):
            state = random.seed(i, frame)
            d, state = random.direction2(state)
            out[i] = d.norm()
    ```
    """
    a = TWO_PI * tack.f32(state >> S8) * SCALE
    return tack.vec2(cos(a), sin(a)), advance(state)


@tack.func
def direction3(state):
    """Draws a unit 3-vector uniformly distributed on the sphere.

    Parameters
    ----------
    state : u32
        The current state.

    Returns
    -------
    value : vec3
        The direction.
    state : u32
        The next state; the draw uses two states.

    Examples
    --------
    The height of points spread evenly on a sphere:

    ```python
    from tack import random

    @tack.kernel
    def example(out, frame):
        for i in range(len(out)):
            state = random.seed(i, frame)
            d, state = random.direction3(state)
            out[i] = d.z
    ```
    """
    a = TWO_PI * tack.f32(state >> S8) * SCALE
    state = advance(state)
    z = tack.f32(state >> S8) * SCALE * 2.0 - 1.0
    r = sqrt(1.0 - z * z)
    return tack.vec3(r * cos(a), r * sin(a), z), advance(state)


# NumPy mirrors: the same functions over arrays of states, for references.

def np_advance(state):
    """Advances generator states by one step on the host, as `advance`.

    Parameters
    ----------
    state : array_like of u32
        The current states.

    Returns
    -------
    numpy.ndarray
        The next states.
    """
    x = np.asarray(state).astype(np.uint32)
    with np.errstate(over="ignore"):
        x = x * np.uint32(MULTIPLIER) + np.uint32(INCREMENT)
        word = ((x >> ((x >> np.uint32(S28)) + np.uint32(S4))) ^ x) * np.uint32(MIX)
    return (word >> np.uint32(S22)) ^ word


def np_seed(index, stream):
    """Makes the states of many elements on the host, as `seed`.

    Parameters
    ----------
    index : array_like of int
        The elements.
    stream : array_like of int
        The stream, one for all or one an element.

    Returns
    -------
    numpy.ndarray
        The states.
    """
    return np_advance(np.asarray(index).astype(np.uint32) ^ np_advance(stream))


def _bits_to_unit(state):
    return (np.asarray(state, np.uint32) >> np.uint32(S8)).astype(np.float32) * np.float32(SCALE)


def np_uniform(state):
    """Draws the numbers `uniform` draws, to the bit, on the host.

    Parameters
    ----------
    state : array_like of u32
        The current states.

    Returns
    -------
    value : numpy.ndarray
        The draws, f32 in ``[0, 1)``.
    state : numpy.ndarray
        The next states.
    """
    return _bits_to_unit(state), np_advance(state)


def np_normal(state):
    """Draws the numbers `normal` draws, to rounding, on the host.

    Parameters
    ----------
    state : array_like of u32
        The current states.

    Returns
    -------
    value : numpy.ndarray
        The draws, f32.
    state : numpy.ndarray
        The next states.
    """
    f = np.float32
    u1 = f(1.0) - _bits_to_unit(state)
    state = np_advance(state)
    u2 = _bits_to_unit(state)
    return np.sqrt(f(-2.0) * np.log(u1)) * np.cos(f(TWO_PI) * u2), np_advance(state)


def np_direction2(state):
    """Draws the vectors `direction2` draws, to rounding, on the host.

    Parameters
    ----------
    state : array_like of u32
        The current states.

    Returns
    -------
    value : numpy.ndarray
        Unit vectors, one a row.
    state : numpy.ndarray
        The next states.
    """
    a = np.float32(TWO_PI) * _bits_to_unit(state)
    return np.stack([np.cos(a), np.sin(a)], axis=-1).astype(np.float32), np_advance(state)


def np_direction3(state):
    """Draws the vectors `direction3` draws, to rounding, on the host.

    Parameters
    ----------
    state : array_like of u32
        The current states.

    Returns
    -------
    value : numpy.ndarray
        Unit vectors, one a row.
    state : numpy.ndarray
        The next states.
    """
    f = np.float32
    a = f(TWO_PI) * _bits_to_unit(state)
    state = np_advance(state)
    z = _bits_to_unit(state) * f(2.0) - f(1.0)
    r = np.sqrt(f(1.0) - z * z)
    return np.stack([r * np.cos(a), r * np.sin(a), z], axis=-1).astype(f), np_advance(state)
