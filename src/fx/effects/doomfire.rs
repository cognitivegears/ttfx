//! doomfire on the fx engine (old engine: effects/doomfire.rs).
//!
//! The simulation is the shared [`Fire`]; this side only maps each
//! cell's look to a pooled visual. Text visuals are memoized by (symbol,
//! palette level), ghost visuals by (palette level, ghost symbol).

use std::collections::HashMap;

use crate::effects::doomfire::{
    final_colors, DoomFireConfig, Fire, GhostLook, TextLook, Tick, GHOST_SYMBOLS, LEVELS,
};
use crate::engine::error::EngineError;
use crate::engine::terminal::CharacterFilter;
use crate::fx::run::Effect;
use crate::fx::visual::{VisualInfo, HAS_COLORS};
use crate::fx::{Engine, FxBuild, Hooks, Sym, Visual, NONE};
use crate::utils::graphics::Color;

struct TextChar {
    slot: u32,
    index: usize,
    sym: Sym,
    final_color: Color,
    caught: bool,
}

pub struct DoomFire {
    config: DoomFireConfig,
    fire: Option<Fire>,
    text: Vec<TextChar>,
    /// (slot, heat index) of every empty cell.
    fill: Vec<(u32, usize)>,
    /// symbol -> visual per palette level, NONE until made
    fire_visuals: HashMap<Sym, Vec<Visual>, FxBuild>,
    ghost_visuals: Vec<[Visual; GHOST_SYMBOLS.len()]>,
    blank: Visual,
}

impl DoomFire {
    pub fn new(config: DoomFireConfig) -> Self {
        DoomFire {
            config,
            fire: None,
            text: Vec::new(),
            fill: Vec::new(),
            fire_visuals: HashMap::default(),
            ghost_visuals: Vec::new(),
            blank: Visual(NONE),
        }
    }

    fn colored(e: &mut Engine, sym: Sym, color: Color) -> Visual {
        e.visuals.make(&e.symbols, VisualInfo { sym, fg: Some(color), bg: None, attrs: HAS_COLORS })
    }

    fn paint(&mut self, e: &mut Engine) {
        let fire = self.fire.as_ref().unwrap();
        for t in &mut self.text {
            let visual = match fire.text_look(t.index, &mut t.caught, t.final_color) {
                TextLook::Hidden => self.blank,
                TextLook::Fire(lvl) => {
                    let visuals = self.fire_visuals.entry(t.sym).or_insert_with(|| vec![Visual(NONE); LEVELS]);
                    if visuals[lvl].0 == NONE {
                        visuals[lvl] = Self::colored(e, t.sym, fire.palette[lvl]);
                    }
                    visuals[lvl]
                }
                TextLook::Settling(color) => Self::colored(e, t.sym, color),
            };
            e.set_visual(t.slot, visual);
        }
        for &(slot, index) in &self.fill {
            let visual = match fire.ghost_look(index) {
                GhostLook::Blank => self.blank,
                GhostLook::Fire(lvl, symbol) => self.ghost_visuals[lvl][symbol],
            };
            e.set_visual(slot, visual);
        }
    }
}

impl Hooks for DoomFire {}

impl Effect for DoomFire {
    fn build(&mut self, e: &mut Engine) -> Result<(), EngineError> {
        let canvas = e.canvas.clone();
        let fire = Fire::new(&self.config, &canvas, e.config.frame_rate).map_err(EngineError::Other)?;
        let space = e.sym(" ");
        self.blank = e.visuals.make(&e.symbols, VisualInfo { sym: space, fg: None, bg: None, attrs: 0 });
        let ghost_syms = GHOST_SYMBOLS.map(|s| e.sym(s));
        self.ghost_visuals =
            fire.ghost_palette.iter().map(|&c| ghost_syms.map(|sym| Self::colored(e, sym, c))).collect();
        let (final_mapping, final_fallback) = final_colors(&self.config, &canvas).map_err(EngineError::Other)?;

        let everything = e.collect_characters(CharacterFilter {
            input_chars: true,
            inner_fill_chars: true,
            outer_fill_chars: true,
            added_chars: false,
        });
        let input_count = e.input_chars.len();
        for (n, slot) in everything.into_iter().enumerate() {
            let coord = e.input_coord(slot);
            let Some(index) = fire.index(coord) else { continue };
            e.set_visible(slot, true);
            let sym = e.input_sym(slot);
            if n < input_count && !e.symbol(sym).trim().is_empty() {
                let final_color = final_mapping.get(&coord).copied().unwrap_or(final_fallback);
                self.text.push(TextChar { slot, index, sym, final_color, caught: false });
            } else {
                self.fill.push((slot, index));
            }
        }
        self.fire = Some(fire);
        self.paint(e);
        Ok(())
    }

    fn next_frame(&mut self, e: &mut Engine) -> bool {
        match self.fire.as_mut().unwrap().tick(&mut e.rng) {
            Tick::Done => return false,
            Tick::Repaint => self.paint(e),
            Tick::Hold => {}
        }
        true
    }
}
