import { NextResponse } from 'next/server';
import { calculateReviewStats } from '@/lib/reviews';

export async function GET() {
  try {
    const stats = calculateReviewStats();
    return NextResponse.json({ stats });
  } catch (err: any) {
    return NextResponse.json({ error: err.message }, { status: 500 });
  }
}
