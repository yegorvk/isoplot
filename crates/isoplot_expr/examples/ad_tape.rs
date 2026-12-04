use isoplot_expr::compile;
use isoplot_tape::{Slot, Tape};

fn main() {
    let tape: Tape<[Slot<f32>; 3], Slot<f32>> =
        compile(&["x", "y", "z"], "y - ln(x^2 - z^2)").unwrap();

    println!("{:#?}", tape.lower_autodiff());
}
