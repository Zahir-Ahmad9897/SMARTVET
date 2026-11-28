import { NextRequest, NextResponse } from 'next/server';
import { getAllReviews, saveDoctorReview, calculateReviewStats } from '@/lib/reviews';
import { DoctorReview } from '@/lib/types';

export async function GET() {
  try {
    const reviews = getAllReviews();
    const stats = calculateReviewStats(reviews);
    return NextResponse.json({
      reviews,
      stats,
    });
  } catch (err: any) {
    return NextResponse.json({ error: err.message }, { status: 500 });
  }
}

export async function POST(req: NextRequest) {
  try {
    const body = (await req.json()) as DoctorReview;
    if (!body || !body.image_id || !body.verdict) {
      return NextResponse.json({ error: 'Missing image_id or verdict' }, { status: 400 });
    }

    const result = saveDoctorReview(body);
    return NextResponse.json({
      success: true,
      stats: result.stats,
    });
  } catch (err: any) {
    return NextResponse.json({ error: err.message }, { status: 500 });
  }
}
