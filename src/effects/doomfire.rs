//! doomfire: the classic DOOM PSX fire, burning up from the bottom of the
//! canvas. The input text sits in the flames and takes its color from the
//! heat beneath it, while a dimmer "ghost" of the fire fills the space around
//! it. After the burn the source goes out, the flames die down and the text
//! settles into the final gradient.
//!
//! Not part of upstream TerminalTextEffects: there is no Python original to
//! match. The simulation lives in [`Fire`], shared with the fx engine's
//! version (fx/effects/doomfire.rs), so both engines draw the same random
//! numbers in the same order and render byte-identical frames.

use clap::Args;

use crate::cli::parse_color;
use crate::effects::common::{
    parse_gradient_direction, parse_gradient_steps, parse_non_negative_float, parse_non_negative_ratio,
    parse_positive_float,
};
use crate::engine::animation::{resolve_color_code, CharacterVisual, Visual, VisualParams};
use crate::engine::canvas::Canvas;
use crate::engine::character::CharId;
use crate::engine::ctx::{EffectHooks, EngineCtx};
use crate::engine::effect::Effect;
use crate::engine::error::EngineError;
use crate::engine::events::EffectCallback;
use crate::engine::terminal::CharacterFilter;
use crate::utils::geometry::Coord;
use crate::utils::graphics::{Color, ColorPair, Gradient, GradientDirection};
use crate::utils::rng::Rng;

#[derive(Args, Debug, Clone)]
pub struct DoomFireConfig {
    /// Space separated, unquoted, list of colors for the fire, coldest first.
    #[arg(long = "fire-colors", num_args = 1.., value_parser = parse_color,
          default_values = ["070707", "470f07", "8f2707", "c74707", "df5707", "cf6f0f",
                            "c78f17", "bfa727", "b7b737", "dfdf9f", "ffffff"])]
    pub fire_colors: Vec<Color>,

    /// Seconds the fire burns at full strength before it goes out.
    #[arg(long = "burn-duration", default_value_t = 10.0, value_parser = parse_non_negative_float)]
    pub burn_duration: f64,

    /// Fire simulation steps per second. The fire rises one row per step.
    #[arg(long = "fire-speed", default_value_t = 30.0, value_parser = parse_positive_float)]
    pub fire_speed: f64,

    /// How high the flames reach, as a fraction of the space between the top of the text and the top of the canvas.
    #[arg(long = "flame-height", default_value_t = 0.5, value_parser = parse_non_negative_ratio)]
    pub flame_height: f64,

    /// Brightness of the fire drawn in the empty space around the text. Use 0 to only color the text.
    #[arg(long = "ghost-intensity", default_value_t = 0.7, value_parser = parse_non_negative_ratio)]
    pub ghost_intensity: f64,

    /// Lowest heat the text is drawn at once it has caught, so it stays readable where the fire is thin.
    #[arg(long = "text-min-heat", default_value_t = 0.45, value_parser = parse_non_negative_ratio)]
    pub text_min_heat: f64,

    /// Sideways drift of the flames: 0 rises straight, 1 sways the most.
    #[arg(long = "wind", default_value_t = 0.5, value_parser = parse_non_negative_ratio)]
    pub wind: f64,

    /// Space separated, unquoted, list of colors for the final color gradient.
    #[arg(long = "final-gradient-stops", num_args = 1.., value_parser = parse_color,
          default_values = ["c74707", "ffb000", "ffe9a0"])]
    pub final_gradient_stops: Vec<Color>,

    /// Number of gradient steps to use.
    #[arg(long = "final-gradient-steps", num_args = 1.., value_parser = parse_gradient_steps,
          default_values = ["12"])]
    pub final_gradient_steps: Vec<i64>,

    /// Direction of the final gradient.
    #[arg(long = "final-gradient-direction", default_value = "vertical", value_parser = parse_gradient_direction)]
    pub final_gradient_direction: GradientDirection,
}

/// Heat levels the fire is quantized to before it is colored.
pub(crate) const LEVELS: usize = 64;
/// Steps the text takes to blend from the fire into the final gradient.
const SETTLE_LEVELS: usize = 16;
/// Ghost fire symbols, from thinnest to densest.
pub(crate) const GHOST_SYMBOLS: [&str; 3] = ["░", "▒", "▓"];
/// Below this heat an empty cell shows no ghost fire at all.
const GHOST_THRESHOLD: f32 = 0.12;
/// Ghost fire only uses this much of the palette, so it stays red and orange
/// instead of dimming the white-hot end into grey.
const GHOST_PALETTE_CAP: f32 = 0.6;
/// Heat at which a text character counts as caught.
const CATCH_HEAT: f32 = 0.1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Ignite,
    Burn,
    Extinguish,
    Done,
}

/// What a text character shows this frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextLook {
    /// Not reached by the flames yet: a blank cell.
    Hidden,
    /// Lit by the fire: palette level.
    Fire(usize),
    /// Settling into its final color: the blended color.
    Settling(Color),
}

/// What an empty cell shows this frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GhostLook {
    Blank,
    /// Palette level and index into GHOST_SYMBOLS.
    Fire(usize, usize),
}

/// The fire simulation and its timeline, independent of either engine.
pub(crate) struct Fire {
    width: usize,
    height: usize,
    heat: Vec<f32>,
    /// The fire palette, LEVELS entries.
    pub palette: Vec<Color>,
    /// The dimmed ghost palette, LEVELS entries.
    pub ghost_palette: Vec<Color>,
    ghost_on: bool,
    mean_decay: f32,
    wind: f64,
    text_min_heat: f32,

    frame_interval: u64,
    frame_count: u64,
    phase: Phase,
    phase_step: u64,
    ignite_steps: u64,
    burn_steps: u64,
    extinguish_steps: u64,
    settle_steps: u64,
    /// Fire source strength, 0..=1.
    source: f32,
    /// How readable the text is (its heat floor scales with this), 0..=1.
    text_reveal: f32,
    /// 0 = text shows the fire, 1 = text shows its final gradient.
    settle: f32,
}

/// What a frame does, from [`Fire::tick`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tick {
    /// The fire moved: repaint, then emit the frame.
    Repaint,
    /// Between simulation steps: emit the frame unchanged.
    Hold,
    /// The effect is over: emit nothing.
    Done,
}

impl Fire {
    pub fn new(config: &DoomFireConfig, canvas: &Canvas, frame_rate: i64) -> Result<Self, String> {
        let width = canvas.right.max(0) as usize;
        let height = canvas.top.max(0) as usize;

        // Fire palette, resampled to LEVELS entries.
        let gradient = Gradient::with_steps(&config.fire_colors, 32, false)?;
        let palette: Vec<Color> = (0..LEVELS)
            .map(|i| {
                let idx = (i * (gradient.spectrum.len() - 1) + (LEVELS - 1) / 2) / (LEVELS - 1);
                gradient.spectrum[idx]
            })
            .collect();
        let ghost = config.ghost_intensity as f32;
        let ghost_palette = (0..LEVELS)
            .map(|i| scale(palette[((i as f32) * GHOST_PALETTE_CAP).round() as usize], ghost))
            .collect();

        // Flames reach the top of the text plus flame_height of the space above it.
        let text_top = canvas.text_top.max(1) as f32;
        let above = (canvas.top as f32 - text_top).max(0.0);
        let reach = (text_top + above * config.flame_height as f32).max(2.0);

        let frame_interval =
            if frame_rate > 0 { ((frame_rate as f64 / config.fire_speed).round() as u64).max(1) } else { 1 };
        let steps = |secs: f64| ((secs * config.fire_speed).round() as u64).max(1);
        Ok(Fire {
            width,
            height,
            heat: vec![0.0; width * height],
            palette,
            ghost_palette,
            ghost_on: config.ghost_intensity > 0.0,
            mean_decay: 1.0 / reach,
            wind: config.wind,
            text_min_heat: config.text_min_heat as f32,
            frame_interval,
            frame_count: 0,
            phase: Phase::Ignite,
            phase_step: 0,
            ignite_steps: steps(1.5),
            burn_steps: steps(config.burn_duration),
            extinguish_steps: steps(1.0),
            settle_steps: steps(2.5),
            source: 0.0,
            text_reveal: 0.0,
            settle: 0.0,
        })
    }

    /// The heat grid index of a canvas coordinate, None off the canvas.
    pub fn index(&self, coord: Coord) -> Option<usize> {
        if coord.column < 1 || coord.row < 1 || coord.column as usize > self.width || coord.row as usize > self.height {
            return None;
        }
        Some((coord.row - 1) as usize * self.width + (coord.column - 1) as usize)
    }

    /// Advance one frame.
    pub fn tick(&mut self, rng: &mut Rng) -> Tick {
        if self.phase == Phase::Done {
            return Tick::Done;
        }
        let step = self.frame_count % self.frame_interval == 0;
        self.frame_count += 1;
        if !step {
            return Tick::Hold;
        }
        self.advance_phase();
        if self.phase != Phase::Done {
            self.step_fire(rng);
        }
        Tick::Repaint
    }

    /// One step of the fire: every cell takes the heat of a cell in the row
    /// below it (shifted sideways by the wind), less a random amount.
    /// Rows are processed top down so heat climbs exactly one row per step.
    fn step_fire(&mut self, rng: &mut Rng) {
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 {
            return;
        }
        for row in (1..h).rev() {
            let below = (row - 1) * w;
            let here = row * w;
            for col in 0..w {
                let shift = if self.wind <= 0.0 || rng.random() >= self.wind { 0 } else { rng.randint(-1, 1) };
                let src_col = (col as i64 + shift).clamp(0, w as i64 - 1) as usize;
                // u^3 has mean 1/4: same average cooling, but a heavy tail
                // that tears the flames into separate tongues.
                let u = rng.random() as f32;
                let decay = u * u * u * 4.0 * self.mean_decay;
                self.heat[here + col] = (self.heat[below + src_col] - decay).max(0.0);
            }
        }
        for col in 0..w {
            let flicker = 0.85 + 0.15 * rng.random() as f32;
            self.heat[col] = self.source * flicker;
        }
    }

    fn advance_phase(&mut self) {
        self.phase_step += 1;
        let t = |step: u64, total: u64| (step as f32 / total.max(1) as f32).min(1.0);
        match self.phase {
            Phase::Ignite => {
                self.source = t(self.phase_step, self.ignite_steps);
                self.text_reveal = self.source;
                if self.phase_step >= self.ignite_steps {
                    self.phase = Phase::Burn;
                    self.phase_step = 0;
                }
            }
            Phase::Burn => {
                if self.phase_step >= self.burn_steps {
                    self.phase = Phase::Extinguish;
                    self.phase_step = 0;
                }
            }
            Phase::Extinguish => {
                self.source = 1.0 - t(self.phase_step, self.extinguish_steps);
                self.settle = t(self.phase_step, self.settle_steps);
                let cold = self.heat.iter().all(|&h| h < 0.01);
                if self.settle >= 1.0 && cold {
                    self.phase = Phase::Done;
                }
            }
            Phase::Done => {}
        }
    }

    /// The look of the text character at heat index `index`; `caught` is
    /// that character's own flag, set the first time the flames reach it.
    pub fn text_look(&self, index: usize, caught: &mut bool, final_color: Color) -> TextLook {
        let heat = self.heat[index];
        if heat >= CATCH_HEAT {
            *caught = true;
        }
        let settle_level = ((self.settle * SETTLE_LEVELS as f32).round() as usize).min(SETTLE_LEVELS);
        if !*caught && settle_level == 0 {
            return TextLook::Hidden;
        }
        let floor = self.text_min_heat * self.text_reveal;
        let lvl = level(floor + (1.0 - floor) * heat);
        if settle_level == 0 {
            TextLook::Fire(lvl)
        } else {
            TextLook::Settling(blend(self.palette[lvl], final_color, settle_level as f32 / SETTLE_LEVELS as f32))
        }
    }

    /// The look of the empty cell at heat index `index`.
    pub fn ghost_look(&self, index: usize) -> GhostLook {
        let heat = self.heat[index];
        if !self.ghost_on || heat < GHOST_THRESHOLD {
            return GhostLook::Blank;
        }
        let span = (1.0 - GHOST_THRESHOLD) / GHOST_SYMBOLS.len() as f32;
        let symbol = (((heat - GHOST_THRESHOLD) / span) as usize).min(GHOST_SYMBOLS.len() - 1);
        GhostLook::Fire(level(heat), symbol)
    }
}

fn level(heat: f32) -> usize {
    ((heat.clamp(0.0, 1.0) * (LEVELS - 1) as f32).round()) as usize
}

fn blend(a: Color, b: Color, t: f32) -> Color {
    let (ar, ag, ab) = a.rgb_ints();
    let (br, bg, bb) = b.rgb_ints();
    let mix = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round().clamp(0.0, 255.0) as u8;
    Color::from_rgb(mix(ar, br), mix(ag, bg), mix(ab, bb))
}

fn scale(c: Color, k: f32) -> Color {
    let (r, g, b) = c.rgb_ints();
    let s = |x: u8| (x as f32 * k).round().clamp(0.0, 255.0) as u8;
    Color::from_rgb(s(r), s(g), s(b))
}

/// Each text character's final color: the final gradient over the text.
pub(crate) fn final_colors(
    config: &DoomFireConfig,
    canvas: &Canvas,
) -> Result<(crate::utils::graphics::CoordColorMap, Color), String> {
    let gradient = Gradient::new(&config.final_gradient_stops, &config.final_gradient_steps, false, false)?;
    let mapping = gradient.build_coordinate_color_mapping(
        canvas.text_bottom,
        canvas.text_top,
        canvas.text_left,
        canvas.text_right,
        config.final_gradient_direction,
    )?;
    Ok((mapping, *gradient.spectrum.last().unwrap()))
}

// ------------------------------------------------------------ old engine

struct TextChar {
    id: CharId,
    index: usize,
    symbol: String,
    final_color: Color,
    caught: bool,
    /// Lazily built visual per palette level while burning.
    fire_visuals: Vec<Option<Visual>>,
}

struct FillChar {
    id: CharId,
    index: usize,
}

pub struct DoomFire {
    config: DoomFireConfig,
    fire: Option<Fire>,
    text: Vec<TextChar>,
    fill: Vec<FillChar>,
    ghost_visuals: Vec<[Visual; GHOST_SYMBOLS.len()]>,
    blank: Visual,
    no_color: bool,
    xterm: bool,
}

impl DoomFire {
    pub fn new(config: DoomFireConfig) -> Self {
        DoomFire {
            config,
            fire: None,
            text: Vec::new(),
            fill: Vec::new(),
            ghost_visuals: Vec::new(),
            blank: CharacterVisual::interned(" ".to_owned(), VisualParams::default()),
            no_color: false,
            xterm: false,
        }
    }

    fn visual(&self, symbol: &str, color: Color) -> Visual {
        CharacterVisual::interned(
            symbol.to_owned(),
            VisualParams {
                colors: Some(ColorPair::new(Some(color), None)),
                fg_color_code: resolve_color_code(Some(&color), self.no_color, self.xterm, None),
                ..Default::default()
            },
        )
    }

    fn paint(&mut self, ctx: &mut EngineCtx) {
        let fire = self.fire.as_ref().unwrap();
        for i in 0..self.text.len() {
            let t = &mut self.text[i];
            let look = fire.text_look(t.index, &mut t.caught, t.final_color);
            let visual = match look {
                TextLook::Hidden => self.blank,
                TextLook::Fire(lvl) => match self.text[i].fire_visuals[lvl] {
                    Some(v) => v,
                    None => {
                        let v = self.visual(&self.text[i].symbol, fire.palette[lvl]);
                        self.text[i].fire_visuals[lvl] = Some(v);
                        v
                    }
                },
                TextLook::Settling(color) => self.visual(&self.text[i].symbol, color),
            };
            ctx.terminal.arena[self.text[i].id.0 as usize].animation.current_character_visual = visual;
        }
        for f in &self.fill {
            let visual = match fire.ghost_look(f.index) {
                GhostLook::Blank => self.blank,
                GhostLook::Fire(lvl, symbol) => self.ghost_visuals[lvl][symbol],
            };
            ctx.terminal.arena[f.id.0 as usize].animation.current_character_visual = visual;
        }
    }
}

impl EffectHooks for DoomFire {
    fn dispatch_callback(&mut self, _ctx: &mut EngineCtx, _character: CharId, _callback: &EffectCallback) {}
}

impl Effect for DoomFire {
    fn build(&mut self, ctx: &mut EngineCtx) -> Result<(), EngineError> {
        self.no_color = ctx.terminal.config.no_color;
        self.xterm = ctx.terminal.config.xterm_colors;
        let canvas = ctx.terminal.canvas.clone();
        let fire = Fire::new(&self.config, &canvas, ctx.terminal.config.frame_rate).map_err(EngineError::Other)?;
        self.ghost_visuals = fire.ghost_palette.iter().map(|&c| GHOST_SYMBOLS.map(|s| self.visual(s, c))).collect();
        let (final_mapping, final_fallback) = final_colors(&self.config, &canvas).map_err(EngineError::Other)?;

        let everything = ctx.terminal.collect_characters(CharacterFilter {
            input_chars: true,
            inner_fill_chars: true,
            outer_fill_chars: true,
            added_chars: false,
        });
        let input_count = ctx.terminal.input_characters.len();
        for (n, id) in everything.into_iter().enumerate() {
            let (coord, symbol) = {
                let ch = &ctx.terminal.arena[id.0 as usize];
                (ch.input_coord, ch.input_symbol.clone())
            };
            let Some(index) = fire.index(coord) else { continue };
            ctx.terminal.set_character_visibility(id, true);
            if n < input_count && !symbol.trim().is_empty() {
                let final_color = final_mapping.get(&coord).copied().unwrap_or(final_fallback);
                self.text.push(TextChar {
                    id,
                    index,
                    symbol,
                    final_color,
                    caught: false,
                    fire_visuals: vec![None; LEVELS],
                });
            } else {
                self.fill.push(FillChar { id, index });
            }
        }
        self.fire = Some(fire);
        self.paint(ctx);
        Ok(())
    }

    fn next_frame(&mut self, ctx: &mut EngineCtx) -> Option<String> {
        match self.fire.as_mut().unwrap().tick(&mut ctx.rng) {
            Tick::Done => return None,
            Tick::Repaint => self.paint(ctx),
            Tick::Hold => {}
        }
        Some(ctx.frame())
    }
}
