// The Loupette mark: a jeweler's loupe seen slightly off-axis, so the barrel
// shows as a crescent around the lens, with two score bars in the lens.
// Drawn on a 24-unit grid. Shared by the header mark and the report image;
// public/favicon.svg repeats these paths by hand.

/** The barrel: an outer ring minus the offset lens, filled even-odd. */
export const MARK_BARREL =
  'M1.5 12a10.5 10.5 0 1 0 21 0a10.5 10.5 0 1 0 -21 0z' +
  'M6.1 10.4a7.5 7.5 0 1 0 15 0a7.5 7.5 0 1 0 -15 0z';

/** Two score bars, a longer one over a shorter one, stroked with round caps. */
export const MARK_BARS = 'M9.75 8.75h7M9.75 12.25h3.5';

export const MARK_BAR_WIDTH = 2.5;
