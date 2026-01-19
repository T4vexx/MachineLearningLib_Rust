use once_cell::sync::Lazy;
use std::sync::Mutex;

struct PrngState {
  state: u64,
  inc: u64,
}

static PRNG: Lazy<Mutex<PrngState>> = Lazy::new(|| {
  Mutex::new(PrngState {
    state: 0x853c49e6748fea9b,
    inc: 0xda3e39cb94b95bdb,
  })
});

pub fn prng_seed_r(rng: &mut PrngState, initstate: u64, initseq: u64) {
  let mut rng = PRNG.lock().unwrap();
  rng.state = 0;
  rng.inc = initseq << 1 | 1;
  prng_rand_r(&mut rng);
   rng.state = rng.state.wrapping_add(initstate);
  prng_rand_r(&mut rng);
}

fn prng_seed(initstate: u64, initseq: u64) {
  let mut rng = PRNG.lock().unwrap();
  prng_seed_r(&mut rng, initstate, initseq);
}

fn prng_rand_r(rng: &mut PrngState) -> u32 {
  let oldstate: u64 = rng.state;
  rng.state = oldstate
    .wrapping_mul(6_364_136_223_846_793_005)
    .wrapping_add(rng.inc);
  let xorshifted: u32 = (((oldstate >> 18) ^ oldstate) >> 27) as u32;
  let rot: u32 = (oldstate >> 59) as u32;
  return  xorshifted.rotate_right(rot);
}

pub fn prng_rand() -> u32 {
  let mut rng = PRNG.lock().unwrap();
  prng_rand_r(&mut rng)
}

fn prng_randf_r(rng: &mut PrngState) -> f32 {
  return (prng_rand_r(rng) as f32) / (u32::MAX as f32)
}

pub fn prng_randf() -> f32 {
  let mut rng = PRNG.lock().unwrap();
  prng_rand_r(&mut rng) as f32 / u32::MAX as f32
}