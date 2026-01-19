use bytemuck;

use std::convert::TryFrom;
use crate::prng::prng_randf;
use std::fs::File;
use std::io::Read;
use std::convert::TryInto;

pub struct Matrix {
  pub rows: u32,
  pub cols: u32,
  pub data: Vec<f32>,
}

pub fn mat_create(rows: u32, cols: u32) -> Matrix {
  let len = u64::from(rows)
    .checked_mul(u64::from(cols))
    .and_then(|v| usize::try_from(v).ok())
    .expect("rows * cols não cabe em usize");

  let mat = Matrix {
    rows,
    cols,
    data: vec![0.0; len],
  };

  mat
}

pub fn mat_load(rows: u32, cols: u32, filename: &str) -> std::io::Result<Matrix> {
  let mut mat = mat_create(rows, cols);
  let mut file = File::open(filename)?;

  let mut buffer = Vec::new();
  file.read_to_end(& mut buffer)?;

  let max_bytes = (rows as usize)
    .checked_mul(cols as usize)
    .unwrap()
    .checked_mul(std::mem::size_of::<f32>())
    .unwrap();

  let bytes_to_copy = buffer.len().min(max_bytes);

  let float_count = bytes_to_copy / std::mem::size_of::<f32>();

  let src_f32: &[f32] = bytemuck::cast_slice(&buffer[..float_count * 4]);

  mat.data[..float_count].copy_from_slice(src_f32);

  Ok(mat)
}

pub fn mat_copy(dst: &mut Matrix, src: &Matrix) -> bool {
  if dst.rows != src.rows || dst.cols != src.cols {
    return false;
  }

  dst.data.copy_from_slice(&src.data);

  return true;
}

pub fn mat_clear(mat: &mut Matrix) {
  mat.data.fill(0.0);
}

pub fn mat_fill(mat: &mut Matrix, value: f32) {
  mat.data.fill(value);
}

pub fn mat_fill_rand(mat: &mut Matrix, lower: f32, upper: f32) {
  for i in 0..mat.data.len() {
    mat.data[i] = prng_randf() * (upper-lower) + lower;
  } 
}

pub fn mat_scale(mat: &mut Matrix, scale: f32) {
  for v in &mut mat.data {
    *v *= scale;
  }
}

pub fn mat_sum(mat: &mut Matrix) -> f32 {
  let mut sum: f32 = 0.0;
  for v in &mat.data {
    sum += *v; 
  }

  sum
}

pub fn mat_argmax(mat: &mut Matrix) -> usize {
  let mut max_i: usize = 0;
  let size = mat.data.len();
  for i in 0..size  {
    if mat.data[i] > mat.data[max_i] {
      max_i = i;
    }
  }

  max_i
}

pub fn mat_add(out: &mut Matrix, a: &Matrix, b: &Matrix) -> bool {
  if a.rows != b.rows || a.cols != b.cols {
    return false;
  }

  if out.rows != a.rows || out.cols != a.cols {
    return false;
  } 

  let size = out.data.len();

  for i in 0..size {
    out.data[i] = a.data[i] + b.data[i]; 
  }

  return true;
}

pub fn mat_sub(out: &mut Matrix, a: &Matrix, b: &Matrix) -> bool {
  if a.rows != b.rows || a.cols != b.cols {
    return false;
  }

  if out.rows != a.rows || out.cols != a.cols {
    return false;
  } 

  let size = out.data.len();

  for i in 0..size {
    out.data[i] = a.data[i] - b.data[i]; 
  }

  return true;
}

fn _mat_mul_nn(out: &mut Matrix, a: &Matrix, b: &Matrix) {
  let rows = out.rows as usize;
  let cols = out.cols as usize;
  let a_cols = a.cols as usize;
  let b_cols = b.cols as usize;

  for i in 0..rows {
    for k in 0..a_cols {
      let a_ik = a.data[k + i * a_cols];
      for j in 0..cols {
        out.data[j + i * cols] += a_ik * b.data[j + k * b_cols];
      }
    }
  }
}

fn _mat_mul_nt(out: &mut Matrix, a: &Matrix, b: &Matrix) {
  let rows = out.rows as usize;
  let cols = out.cols as usize;
  let a_cols = a.cols as usize;
  let b_cols = b.cols as usize;

  for i in 0..rows {
    for j in 0..cols {
      for k in 0..a_cols {
        out.data[j + i * cols] += a.data[k + i * a_cols] * b.data[k + j * b_cols];
      }
    }
  }
}

fn _mat_mul_tn(out: &mut Matrix, a: &Matrix, b: &Matrix) {
  let rows = out.rows as usize;
  let cols = out.cols as usize;
  let a_rows = a.rows as usize;
  let b_cols = b.cols as usize;
  let a_cols = a.cols as usize;

  for k in 0..a_rows {
    for i in 0..rows {
      for j in 0..cols {
        out.data[j + i * cols] += a.data[i + k * a_cols] * b.data[j + k * b_cols];
      }
    }
  }
}

fn _mat_mul_tt(out: &mut Matrix, a: &Matrix, b: &Matrix) {
  let rows = out.rows as usize;
  let cols = out.cols as usize;
  let a_rows = a.rows as usize;
  let b_cols = b.cols as usize;
  let a_cols = a.cols as usize;

  for i in 0..rows {
    for j in 0..cols {
        for k in 0..a_rows  {
        out.data[j + i * cols] += a.data[i + k * a_cols] * b.data[k + j * b_cols];
      }
    }
  }
}

pub fn mat_mul(out: &mut Matrix, a: &Matrix, b: &Matrix, zero_out: bool, transpose_a: bool, transpose_b: bool) -> bool {
  let a_rows = if transpose_a == true {a.cols} else {a.rows};
  let a_cols = if transpose_a == true {a.rows} else {a.cols};
  let b_rows = if transpose_b == true {b.cols} else {b.rows};
  let b_cols = if transpose_b == true {b.rows} else {b.cols};

  if a_cols != b_rows {
    return false;
  }

  if out.rows != a_rows || out.cols != b_cols {
    return false;
  }

  if zero_out == true {
    mat_clear(out);
  }

  let transpose: u32 = ((transpose_a as u32) << 1) | (transpose_b as u32);
  match (transpose) {
    0b00 => _mat_mul_nn(out, a, b),
    0b01 => _mat_mul_nt(out, a, b),
    0b10 => _mat_mul_tn(out, a, b),
    0b11 => _mat_mul_tt(out, a, b),
    _ => unreachable!(),
  }

  return true;
}

pub fn mat_relu(out: &mut Matrix, mat_in: &Matrix) -> bool {
  if out.rows != mat_in.rows || out.cols != out.cols {
    return false;
  }

  let size = out.data.len();
  for i in 0..size {
    out.data[i] = f32::max(0.0, mat_in.data[i]);
  }

  return true;
}

pub fn mat_softmax(out: &mut Matrix, mat_in: &Matrix) -> bool {
  if out.rows != mat_in.rows || out.cols != out.cols {
    return false;
  }

  let mut sum: f32 = 0.0;
  let size = out.data.len();
  for i in 0..size {
    out.data[i] = libm::expf(mat_in.data[i]);
    sum += out.data[i];
  }

  mat_scale(out, 1.0/sum);

  return true;
}

pub fn mat_cross_entropy(out: &mut Matrix, p: &Matrix, q: &Matrix) -> bool {
  if p.rows != q.rows || p.cols != q.cols {
    return false;
  }
  if out.rows != q.rows || out.cols != q.cols {
    return false;
  }

  let size = out.data.len();
  for i in 0..size {
    out.data[i] = if p.data[i] == 0.0 { 0.0 } else { p.data[i] * -(libm::logf(q.data[i])) };
  }

  return true;
}

pub fn mat_relu_add_grad(out: &mut Matrix, mat_in: &Matrix, grad: &Matrix) -> bool {
  if out.rows != mat_in.rows || out.cols != mat_in.cols {
    return false;
  }
  if out.rows != grad.rows || out.cols != grad.cols {
    return false;
  }

  let size = out.data.len();
  for i in 0..size {
    out.data[i] += if mat_in.data[i] > 0.0 { grad.data[i] } else {0.0};   
  }

  return true;
}

pub fn mat_softmax_add_grad(out: &mut Matrix, softmax_out: &Matrix, grad: &Matrix) -> bool {
  if softmax_out.rows != 1 && softmax_out.cols != 1 {
    return false;
  }
  
  let size: usize = usize::max(softmax_out.rows as usize, softmax_out.cols as usize);
  let mut jacobian: Matrix = mat_create(size as u32, size as u32);

  for i in 0..size {
    for j in 0..size {
      let delta: f32 = if i == j { 1.0 } else { 0.0 };
      jacobian.data[j+i*size] = softmax_out.data[i] * delta - softmax_out.data[j];
    }
  }

  mat_mul(out, &jacobian, grad, false, false, false);

  return true;
}

pub fn mat_cross_entropy_add_grad(p_grad: Option<&mut Matrix>, q_grad: Option<&mut Matrix>, p: &Matrix, q: &Matrix, grad: &Matrix) -> bool {
  if p.rows != q.rows || p.cols != q.cols {
    return false;
  }

  let size: usize = p.data.len();
  if let Some(p_grad) = p_grad {
    if p_grad.rows != p.rows || p_grad.cols != p.cols {
      return false;
    }

    for i in 0..size {
      p_grad.data[i] += -libm::logf(q.data[i]) * grad.data[i];
    }
  }


  if let Some(q_grad) = q_grad {
    if q_grad.rows != p.rows || q_grad.cols != p.cols {
      return false;
    }

    for i in 0..size {
      q_grad.data[i] += -p.data[i] / q.data[i] * grad.data[i];
    }
  }

  return true;
}



