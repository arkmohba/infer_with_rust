use std::time::Instant;

use rayon::prelude::*;

fn main() {
    let size: usize = 10_000_000;
    let v1: Vec<i64> = (0..size as i64).collect();
    let v2: Vec<i64> = (0..size as i64).collect();
    let mut result: Vec<i64> = Vec::with_capacity(size as usize);

    println!("Start");
    let start = Instant::now();

    for i in 0..size {
        result.push(v1[i] + v2[i]);
    }

    let duration = start.elapsed();
    println!("Finished: duration {:?}", duration);
    println!("first element of result: {}", result[0]);
    println!("finale element of result: {}", result[size - 1]);
    
    println!("Start Parallel");
    let start = Instant::now();
    
    let result: Vec<i64> = v1.par_iter().zip(v2.par_iter()).map(|(a, b)| a + b).collect();

    let duration = start.elapsed();
    println!("Finished Parallel: duration {:?}", duration);
    println!("first element of result: {}", result[0]);
    println!("finale element of result: {}", result[size - 1]);
}
